"""staff_candidates.face_embedding / face_jpeg: the person's best camera face

Revision ID: f2a5b8c3d0e6
Revises: e1f4a7b2c9d5
Create Date: 2026-12-25 13:00:00.000000

Accepting a «Новые лица» card makes it one of the employee's faces. Existing
cards have none (empty): accepting them works as before.
"""
from __future__ import annotations

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = 'f2a5b8c3d0e6'
down_revision: str | None = 'e1f4a7b2c9d5'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table('staff_candidates', schema=None) as batch_op:
        batch_op.add_column(sa.Column('face_embedding', sa.JSON(), nullable=True))
        batch_op.add_column(sa.Column('face_jpeg', sa.LargeBinary(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table('staff_candidates', schema=None) as batch_op:
        batch_op.drop_column('face_jpeg')
        batch_op.drop_column('face_embedding')
