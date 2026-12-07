"""camera type (hikvision / onvif / rtsp) and each camera's own login

Revision ID: b4f1c2d3e5a6
Revises: 7c2e9d4a1b3f
Create Date: 2026-12-07 10:00:00.000000

Existing cameras: one whose link is exactly what the store's shared login,
port and path make from its IP becomes "hikvision" with no login of its own
(it keeps following the shared login, as before). Any other link stays as it
is, as an "rtsp" camera — nothing that works today changes.
"""
from __future__ import annotations

from collections.abc import Sequence
from urllib.parse import quote, urlsplit

from alembic import op
import sqlalchemy as sa


revision: str = 'b4f1c2d3e5a6'
down_revision: str | None = '7c2e9d4a1b3f'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _path(value: str) -> str:
    # Same rule as storeguard.cloud.schemas.normalize_stream_path at this revision.
    value = (value or "").strip()
    if "://" in value:
        parts = urlsplit(value)
        value = parts.path + (f"?{parts.query}" if parts.query else "")
    if not value:
        return "/ch1/main/av_stream"
    return value if value.startswith("/") else "/" + value


def _shared_link(ip: str, defaults) -> str:
    # What adding this camera "by IP" produced (schemas.build_camera_source).
    port = defaults.port if defaults else 554
    path = _path(defaults.stream_path if defaults else "")
    user = (defaults.username or "").strip() if defaults else ""
    pw = (defaults.password or "").strip() if defaults else ""
    auth = f"{quote(user, safe='')}:{quote(pw, safe='')}@" if user else ""
    host = f"[{ip}]" if ":" in ip else ip
    return f"rtsp://{auth}{host}:{port}{path}"


def upgrade() -> None:
    with op.batch_alter_table('cameras', schema=None) as batch_op:
        batch_op.add_column(sa.Column('kind', sa.String(length=16), server_default='rtsp', nullable=False))
        batch_op.add_column(sa.Column('username', sa.String(length=120), server_default='', nullable=False))
        batch_op.add_column(sa.Column('password', sa.String(length=200), server_default='', nullable=False))
        batch_op.add_column(sa.Column('port', sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column('stream_path', sa.String(length=200), server_default='', nullable=False))
        batch_op.add_column(sa.Column('onvif_port', sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column('stream', sa.String(length=8), server_default='main', nullable=False))

    conn = op.get_bind()
    defaults = {
        row.tenant_id: row
        for row in conn.execute(
            sa.text("SELECT tenant_id, username, password, port, stream_path FROM camera_defaults")
        )
    }
    for cam in conn.execute(sa.text("SELECT id, tenant_id, source FROM cameras")).fetchall():
        try:
            ip = urlsplit(cam.source).hostname or ""
        except ValueError:
            continue
        if ip and cam.source == _shared_link(ip, defaults.get(cam.tenant_id)):
            conn.execute(
                sa.text("UPDATE cameras SET kind = 'hikvision' WHERE id = :id"), {"id": cam.id}
            )


def downgrade() -> None:
    with op.batch_alter_table('cameras', schema=None) as batch_op:
        batch_op.drop_column('stream')
        batch_op.drop_column('onvif_port')
        batch_op.drop_column('stream_path')
        batch_op.drop_column('port')
        batch_op.drop_column('password')
        batch_op.drop_column('username')
        batch_op.drop_column('kind')
