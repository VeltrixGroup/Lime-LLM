"""Session helpers and auth dependencies.

Login state is a signed cookie (Starlette ``SessionMiddleware``) holding the
user id and the *active* tenant id.  ``current_membership`` is the tenant-scoping
gate: it resolves the caller to a membership they actually hold, so a forged or
stale ``tenant_id`` can never grant access to another store's data.
"""

from __future__ import annotations

import hashlib

from datetime import datetime, timezone

from fastapi import Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from storeguard.cloud.db import get_db
from storeguard.cloud.models import (
    DEFAULT_ROLES,
    PERMISSIONS,
    ROLE_OWNER,
    ROLE_SECURITY,
    ROLE_STAFF,
    AgentKey,
    Membership,
    Role,
    User,
)
from storeguard.cloud.security import hash_token

_USER_KEY = "user_id"
_TENANT_KEY = "tenant_id"
_PASSWORD_KEY = "pwv"


def password_version(password_hash: str) -> str:
    """A short fingerprint of the stored password hash, kept in the session.

    Sessions are signed cookies valid for two weeks; without this a changed
    or reset password left every old login working. A session whose
    fingerprint no longer matches the user's password is logged out.
    """
    return hashlib.sha256((password_hash or "").encode("utf-8")).hexdigest()[:16]


def session_valid(session: dict, user: User) -> bool:
    """The session was made with the user's current password."""
    return session.get(_PASSWORD_KEY) == password_version(user.password_hash)


def login_session(
    request: Request, user_id: str, tenant_id: str, password_hash: str | None = None
) -> None:
    """Mark the session as logged in for ``user_id`` on ``tenant_id``.

    ``password_hash``: the user's current one (signup, login, password
    change); leave it out to only switch the store of a logged-in session.
    """
    request.session[_USER_KEY] = user_id
    request.session[_TENANT_KEY] = tenant_id
    if password_hash is not None:
        request.session[_PASSWORD_KEY] = password_version(password_hash)


def logout_session(request: Request) -> None:
    """Clear all session state (logout)."""
    request.session.clear()


def current_user(
    request: Request, db: Session = Depends(get_db)
) -> User:
    """Return the logged-in, active user or raise 401."""
    user_id = request.session.get(_USER_KEY)
    if not user_id:
        raise HTTPException(status_code=401, detail="not authenticated")
    user = db.get(User, user_id)
    if user is None or not user.is_active or not session_valid(request.session, user):
        # Stale/invalid session (or the password changed since) — drop it so
        # the client is told to log in again.
        request.session.clear()
        raise HTTPException(status_code=401, detail="not authenticated")
    return user


def current_membership(
    request: Request,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
) -> Membership:
    """Return the caller's membership in the active tenant, or raise.

    This is the isolation boundary: the tenant id comes from the signed
    session, but access is only granted if a matching membership row exists,
    so a user can never act on a tenant they don't belong to.
    """
    tenant_id = request.session.get(_TENANT_KEY)
    if not tenant_id:
        raise HTTPException(status_code=401, detail="no active tenant")
    membership = db.scalar(
        select(Membership).where(
            Membership.user_id == user.id,
            Membership.tenant_id == tenant_id,
        )
    )
    if membership is None:
        raise HTTPException(status_code=403, detail="not a member of this tenant")
    return membership


def ensure_system_roles(db: Session, tenant_id: str) -> dict[str, Role]:
    """Create any missing built-in :class:`Role` rows for a tenant; return all roles."""
    roles = {r.key: r for r in db.scalars(select(Role).where(Role.tenant_id == tenant_id))}
    missing = [key for key in DEFAULT_ROLES if key not in roles]
    if not missing:
        return roles
    # Race-free: two requests of a store loading its roles at once used to
    # collide on (tenant, key) and one failed with an IntegrityError.
    from storeguard.cloud.db import insert_missing

    for key in missing:
        spec = DEFAULT_ROLES[key]
        insert_missing(
            db, Role, tenant_id=tenant_id, key=key, name=spec["name"], color=spec["color"],
            permissions=list(spec["permissions"]), is_system=True,
        )
    db.flush()
    return {
        r.key: r
        for r in db.scalars(
            select(Role).where(Role.tenant_id == tenant_id).execution_options(populate_existing=True)
        )
    }


def permissions_of(db: Session, membership: Membership) -> set[str]:
    """The permission keys a membership holds (the owner holds all)."""
    if membership.role == ROLE_OWNER:
        return set(PERMISSIONS)
    key = ROLE_SECURITY if membership.role == ROLE_STAFF else membership.role
    role = db.scalar(
        select(Role).where(Role.tenant_id == membership.tenant_id, Role.key == key)
    )
    if role is None:
        spec = DEFAULT_ROLES.get(key)
        return set(spec["permissions"]) if spec else set()
    return set(role.permissions or [])


def require_perm(perm: str):
    """Dependency factory: 403 unless the caller's role holds ``perm``."""
    if perm not in PERMISSIONS:
        raise ValueError(f"unknown permission {perm!r}")

    def _dep(
        db: Session = Depends(get_db),
        membership: Membership = Depends(current_membership),
    ) -> Membership:
        if perm not in permissions_of(db, membership):
            raise HTTPException(status_code=403, detail=f"permission '{perm}' required")
        return membership

    return _dep


def require_owner(
    membership: Membership = Depends(current_membership),
) -> Membership:
    """Like :func:`current_membership` but 403s unless the caller is an owner."""
    if membership.role != ROLE_OWNER:
        raise HTTPException(status_code=403, detail="owner role required")
    return membership


def _extract_agent_token(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip() or None
    return request.headers.get("x-agent-key", "").strip() or None


def current_agent(
    request: Request, db: Session = Depends(get_db)
) -> AgentKey:
    """Authenticate an edge agent by its token (Bearer / X-Agent-Key).

    This is the agent-side tenant boundary: the returned key's ``tenant_id``
    scopes every agent request, so an agent can only ever see or write its own
    tenant's data. Also stamps ``last_seen_at`` for liveness.
    """
    token = _extract_agent_token(request)
    if not token:
        raise HTTPException(status_code=401, detail="agent token required")
    key = db.scalar(
        select(AgentKey).where(
            AgentKey.token_hash == hash_token(token),
            AgentKey.revoked.is_(False),
        )
    )
    if key is None:
        raise HTTPException(status_code=401, detail="invalid or revoked agent token")
    key.last_seen_at = datetime.now(timezone.utc)
    db.commit()
    return key
