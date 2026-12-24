"""Cabinet API for faces: the stop-list, incident face photos, employees' faces.

* ``/api/faces/seen`` — faces from theft incidents, one card per person,
  listed by themselves as the cameras raise incidents.
* ``/api/stoplist`` — faces of people who stole: added from an incident
  («Добавить в стоп-лист»), seen again -> a «Человек из стоп-листа» incident.
* ``/api/incidents/{id}/face.jpg`` — the best photo of the incident person's face.
* ``/api/employees/{id}/faces`` — employees' face photos (uploaded, or taken
  from an incident): the cameras then recognise staff by face, not only by
  clothes, and an employee's own theft is reported with their name.

Uploaded photos are turned into face vectors here, with the same models the
cameras use (:mod:`storeguard.faces`); on a server without them (the cloud
image has no detection stack) uploading answers 503.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from storeguard.cloud import services
from storeguard.cloud.auth import require_perm
from storeguard.cloud.db import get_db
from storeguard.cloud.models import (
    INCIDENT_FALSE,
    KIND_CATEGORY,
    Employee,
    EmployeeFace,
    Event,
    Membership,
    StopListFace,
    User,
)
from storeguard.faces import STAFF_FACE_THRESHOLD, STOPLIST_THRESHOLD

#: Largest photo accepted for an employee's face.
MAX_PHOTO_BYTES = 8 * 1024 * 1024

#: «Замеченные лица»: people from incidents where they may have stolen.
#: Not "Человек из стоп-листа" (already listed) and not an employee's own
#: incidents (they are known by name); phone / idle are about staff.
_NOT_SUSPECT_KINDS = tuple(
    k for k, c in KIND_CATEGORY.items() if c not in ("theft", "cash") or k in ("stoplist", "staff_conceal")
)
#: At most this many incidents are looked at, and this many people shown.
_SEEN_MAX_EVENTS = 500
_SEEN_MAX_PEOPLE = 60


def _unit(vec: Any) -> np.ndarray | None:
    """A stored face vector, normalised; ``None`` if missing or malformed."""
    if not vec or len(vec) != 512:
        return None
    v = np.asarray(vec, dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else None


def _matrix(vecs: list[Any]) -> np.ndarray:
    rows = [u for u in (_unit(v) for v in vecs) if u is not None]
    return np.stack(rows) if rows else np.zeros((0, 512), np.float32)


class StopListIn(BaseModel):
    event_id: str = Field(min_length=1, max_length=32)
    note: str = Field(default="", max_length=200)


class StopListPatch(BaseModel):
    note: str = Field(default="", max_length=200)


class FromIncidentIn(BaseModel):
    event_id: str = Field(min_length=1, max_length=32)


def _models_or_503():
    """The face models, or a 503 the panel can show as is."""
    from storeguard import faces

    if not faces.enabled():
        raise HTTPException(status_code=503, detail="Распознавание лиц выключено на этом сервере.")
    models = faces.get_models()
    if models is None:
        state = faces.models_state()
        if state == "failed":
            raise HTTPException(
                status_code=503,
                detail="Модели лиц не загрузились — проверьте интернет на ПК магазина и перезапустите.",
            )
        raise HTTPException(status_code=503, detail="Модели лиц ещё загружаются — попробуйте через минуту.")
    return models


def build_faces_router() -> APIRouter:  # noqa: C901 - one router per screen set
    r = APIRouter()

    def _event(db: Session, membership: Membership, event_id: str) -> Event:
        ev = db.scalar(select(Event).where(Event.id == event_id, Event.tenant_id == membership.tenant_id))
        if ev is None:
            raise HTTPException(status_code=404, detail="incident not found")
        return ev

    def _entry(db: Session, membership: Membership, sid: str) -> StopListFace:
        s = db.scalar(select(StopListFace).where(StopListFace.id == sid, StopListFace.tenant_id == membership.tenant_id))
        if s is None:
            raise HTTPException(status_code=404, detail="not on the stop-list")
        return s

    def _employee(db: Session, membership: Membership, emp_id: str) -> Employee:
        e = db.scalar(select(Employee).where(Employee.id == emp_id, Employee.tenant_id == membership.tenant_id))
        if e is None:
            raise HTTPException(status_code=404, detail="employee not found")
        return e

    def _entry_out(db: Session, s: StopListFace, seen: dict[str, tuple[int, Any]]) -> dict[str, Any]:
        src = db.get(Event, s.source_event_id) if s.source_event_id else None
        user = db.get(User, s.created_by) if s.created_by else None
        count, last = seen.get(s.id, (0, None))
        return {
            "id": s.id,
            "note": s.note,
            "has_photo": s.photo_jpeg is not None,
            "created_at": services.as_utc(s.created_at).isoformat(),
            "created_by": (user.full_name or user.email) if user else None,
            "source_event_id": src.id if src else None,
            "source_num": src.number if src else None,
            "seen_count": count,
            "last_seen": services.as_utc(last).isoformat() if last else None,
        }

    # ---------- status ----------

    @r.get("/api/faces/status")
    def faces_status(membership: Membership = Depends(require_perm("archive"))) -> dict:
        from storeguard import faces

        return {"enabled": faces.enabled(), "state": faces.models_state() if faces.enabled() else "off"}

    # ---------- incident face ----------

    @r.get("/api/incidents/{event_id}/face.jpg")
    def incident_face(
        event_id: str,
        db: Session = Depends(get_db),
        membership: Membership = Depends(require_perm("archive")),
    ) -> Response:
        ev = _event(db, membership, event_id)
        if not ev.face_jpeg:
            raise HTTPException(status_code=404, detail="no face")
        return Response(content=ev.face_jpeg, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=60"})

    # ---------- faces the cameras caught ----------

    @r.get("/api/faces/seen")
    def faces_seen(
        days: int = Query(7, ge=1, le=90),
        db: Session = Depends(get_db),
        membership: Membership = Depends(require_perm("archive")),
    ) -> dict:
        """Faces from theft incidents of the last ``days``, one entry per person.

        The same face in several incidents is one person ("замечен 3 раза").
        Left out: false alarms, known employees, people already on the stop-list.
        """
        tid = membership.tenant_id
        rows = db.execute(
            select(Event.id, Event.number, Event.ts, Event.kind, Event.message, Event.camera_name, Event.face_embedding)
            .where(
                Event.tenant_id == tid,
                Event.face_jpeg.is_not(None),
                Event.ts >= services.utcnow() - timedelta(days=days),
                Event.employee_id.is_(None),
                Event.status != INCIDENT_FALSE,
                Event.kind.not_in(_NOT_SUSPECT_KINDS),
            )
            .order_by(Event.ts.desc())
            .limit(_SEEN_MAX_EVENTS)
        ).all()
        listed = db.execute(
            select(StopListFace.embedding, StopListFace.source_event_id).where(StopListFace.tenant_id == tid)
        ).all()
        sources = {s for _, s in listed if s}
        stop = _matrix([e for e, _ in listed])
        staff = _matrix(db.scalars(
            select(EmployeeFace.embedding).join(Employee).where(Employee.tenant_id == tid, Employee.active.is_(True))
        ).all())

        people: list[dict[str, Any]] = []  # newest first
        for row in rows:
            if row.id in sources:
                continue
            vec = _unit(row.face_embedding)
            person = None
            if vec is not None:
                if len(stop) and float((stop @ vec).max()) >= STOPLIST_THRESHOLD:
                    continue  # already on the stop-list
                if len(staff) and float((staff @ vec).max()) >= STAFF_FACE_THRESHOLD:
                    continue  # one of the employees
                person = next(
                    (p for p in people if p["vecs"] and max(float(v @ vec) for v in p["vecs"]) >= STOPLIST_THRESHOLD),
                    None,
                )
            if person is None:
                person = {"vecs": [], "rows": []}
                people.append(person)
            person["rows"].append(row)
            if vec is not None:
                person["vecs"].append(vec)

        def out(p: dict[str, Any]) -> dict[str, Any]:
            newest, oldest = p["rows"][0], p["rows"][-1]
            clear = next((r for r in p["rows"] if _unit(r.face_embedding) is not None), None)
            return {
                "id": newest.id,
                #: Incident whose face is shown (the newest).
                "photo_event_id": newest.id,
                #: Incident to add to the stop-list / mark as staff (a clear face), if any.
                "event_id": clear.id if clear else None,
                "count": len(p["rows"]),
                "first_seen": services.as_utc(oldest.ts).isoformat(),
                "last_seen": services.as_utc(newest.ts).isoformat(),
                "cameras": sorted({r.camera_name for r in p["rows"] if r.camera_name}),
                "incidents": [
                    {"id": r.id, "num": r.number, "message": r.message or r.kind,
                     "ts": services.as_utc(r.ts).isoformat()}
                    for r in p["rows"][:5]
                ],
            }

        return {"items": [out(p) for p in people[:_SEEN_MAX_PEOPLE]], "total": len(people), "days": days}

    # ---------- stop-list ----------

    @r.get("/api/stoplist")
    def stoplist(
        db: Session = Depends(get_db),
        membership: Membership = Depends(require_perm("archive")),
    ) -> dict:
        rows = db.scalars(
            select(StopListFace)
            .where(StopListFace.tenant_id == membership.tenant_id)
            .order_by(StopListFace.created_at.desc())
        ).all()
        seen = {
            sid: (n, last)
            for sid, n, last in db.execute(
                select(Event.stoplist_id, func.count(), func.max(Event.ts))
                .where(Event.tenant_id == membership.tenant_id, Event.stoplist_id.is_not(None))
                .group_by(Event.stoplist_id)
            ).all()
        }
        return {"items": [_entry_out(db, s, seen) for s in rows], "total": len(rows)}

    @r.post("/api/stoplist", status_code=201)
    def add_to_stoplist(
        body: StopListIn,
        db: Session = Depends(get_db),
        membership: Membership = Depends(require_perm("resolve")),
    ) -> dict:
        ev = _event(db, membership, body.event_id)
        if not ev.face_jpeg:
            raise HTTPException(status_code=400, detail="В этом инциденте нет лица человека.")
        if not ev.face_embedding:
            raise HTTPException(
                status_code=400, detail="Лицо слишком мелкое или нечёткое, чтобы узнать человека снова."
            )
        dup = db.scalar(select(StopListFace).where(
            StopListFace.tenant_id == membership.tenant_id, StopListFace.source_event_id == ev.id))
        if dup is not None:
            raise HTTPException(status_code=409, detail="Этот человек уже в стоп-листе.")
        s = StopListFace(
            tenant_id=membership.tenant_id,
            note=body.note.strip(),
            embedding=ev.face_embedding,
            photo_jpeg=ev.face_jpeg,
            source_event_id=ev.id,
            created_by=membership.user_id,
        )
        db.add(s)
        db.commit()
        return _entry_out(db, s, {})

    @r.patch("/api/stoplist/{sid}")
    def edit_stoplist(
        sid: str,
        body: StopListPatch,
        db: Session = Depends(get_db),
        membership: Membership = Depends(require_perm("resolve")),
    ) -> dict:
        s = _entry(db, membership, sid)
        s.note = body.note.strip()
        db.commit()
        return _entry_out(db, s, {})

    @r.delete("/api/stoplist/{sid}")
    def remove_from_stoplist(
        sid: str,
        db: Session = Depends(get_db),
        membership: Membership = Depends(require_perm("resolve")),
    ) -> dict:
        db.delete(_entry(db, membership, sid))
        db.commit()
        return {"removed": True}

    @r.get("/api/stoplist/{sid}/photo.jpg")
    def stoplist_photo(
        sid: str,
        db: Session = Depends(get_db),
        membership: Membership = Depends(require_perm("archive")),
    ) -> Response:
        s = _entry(db, membership, sid)
        if s.photo_jpeg is None:
            raise HTTPException(status_code=404, detail="no photo")
        return Response(content=s.photo_jpeg, media_type="image/jpeg")

    # ---------- employees' faces ----------

    def _face_out(f: EmployeeFace) -> dict[str, Any]:
        return {"id": f.id, "created_at": services.as_utc(f.created_at).isoformat()}

    @r.get("/api/employees/{emp_id}/faces")
    def employee_faces(
        emp_id: str,
        db: Session = Depends(get_db),
        membership: Membership = Depends(require_perm("staff_stats")),
    ) -> dict:
        e = _employee(db, membership, emp_id)
        return {"items": [_face_out(f) for f in e.faces]}

    @r.post("/api/employees/{emp_id}/faces", status_code=201)
    async def upload_employee_face(
        emp_id: str,
        photo: UploadFile = File(...),
        db: Session = Depends(get_db),
        membership: Membership = Depends(require_perm("staff_tag")),
    ) -> dict:
        e = _employee(db, membership, emp_id)
        data = await photo.read(MAX_PHOTO_BYTES + 1)
        if len(data) > MAX_PHOTO_BYTES:
            raise HTTPException(status_code=413, detail="Фото больше 8 МБ.")
        models = _models_or_503()
        found = models.from_photo(data)
        if found is None:
            raise HTTPException(
                status_code=400,
                detail="На фото не найдено лицо. Нужен снимок лица анфас, без очков и маски.",
            )
        vec, face_jpeg, quality = found
        from storeguard.faces import MATCH_MIN_QUALITY

        if quality < MATCH_MIN_QUALITY:
            raise HTTPException(
                status_code=400,
                detail="Лицо на фото мелкое, нечёткое или повёрнуто — загрузите другое: анфас, при хорошем свете.",
            )
        f = EmployeeFace(employee_id=e.id, embedding=[round(float(v), 6) for v in vec], photo_jpeg=face_jpeg or None)
        db.add(f)
        db.commit()
        return _face_out(f)

    @r.post("/api/employees/{emp_id}/faces/from-incident", status_code=201)
    def employee_face_from_incident(
        emp_id: str,
        body: FromIncidentIn,
        db: Session = Depends(get_db),
        membership: Membership = Depends(require_perm("staff_tag")),
    ) -> dict:
        """«Это наш сотрудник»: the incident's face becomes one of the employee's."""
        e = _employee(db, membership, emp_id)
        ev = _event(db, membership, body.event_id)
        if not ev.face_jpeg or not ev.face_embedding:
            raise HTTPException(status_code=400, detail="В этом инциденте нет лица, по которому можно узнать человека.")
        f = EmployeeFace(employee_id=e.id, embedding=ev.face_embedding, photo_jpeg=ev.face_jpeg)
        db.add(f)
        db.commit()
        return _face_out(f)

    def _face(db: Session, membership: Membership, emp_id: str, fid: str) -> EmployeeFace:
        e = _employee(db, membership, emp_id)
        f = next((x for x in e.faces if x.id == fid), None)
        if f is None:
            raise HTTPException(status_code=404, detail="face not found")
        return f

    @r.get("/api/employees/{emp_id}/faces/{fid}/photo.jpg")
    def employee_face_photo(
        emp_id: str,
        fid: str,
        db: Session = Depends(get_db),
        membership: Membership = Depends(require_perm("staff_stats")),
    ) -> Response:
        f = _face(db, membership, emp_id, fid)
        if f.photo_jpeg is None:
            raise HTTPException(status_code=404, detail="no photo")
        return Response(content=f.photo_jpeg, media_type="image/jpeg")

    @r.delete("/api/employees/{emp_id}/faces/{fid}")
    def delete_employee_face(
        emp_id: str,
        fid: str,
        db: Session = Depends(get_db),
        membership: Membership = Depends(require_perm("staff_tag")),
    ) -> dict:
        db.delete(_face(db, membership, emp_id, fid))
        db.commit()
        return {"removed": True}

    return r
