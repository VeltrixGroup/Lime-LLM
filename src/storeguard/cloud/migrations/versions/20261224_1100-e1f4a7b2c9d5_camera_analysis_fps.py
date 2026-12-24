"""cameras.analysis_fps: how many frames a second each camera is analysed

Revision ID: e1f4a7b2c9d5
Revises: d8e3f9a2b4c1
Create Date: 2026-12-24 11:00:00.000000

Empty (every existing camera) = the store's default (``detector.max_fps``,
12) — nothing changes until the owner picks a rate for a camera.
"""
from __future__ import annotations

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = 'e1f4a7b2c9d5'
down_revision: str | None = 'd8e3f9a2b4c1'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table('cameras', schema=None) as batch_op:
        batch_op.add_column(sa.Column('analysis_fps', sa.Integer(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table('cameras', schema=None) as batch_op:
        batch_op.drop_column('analysis_fps')
