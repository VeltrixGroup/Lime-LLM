"""faces: a face photo per incident, employees' face photos, the stop-list

Revision ID: d8e3f9a2b4c1
Revises: c7d2e8f1a9b3
Create Date: 2026-12-23 10:00:00.000000

* ``events.face_jpeg`` / ``face_embedding``: the best photo of the person's
  face and its vector; ``stoplist_id``: which stop-list entry a sighting matched.
* ``employee_faces``: employees' face photos (recognises staff by face).
* ``stoplist_faces``: faces the owner put on the stop-list.
"""
from __future__ import annotations

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = 'd8e3f9a2b4c1'
down_revision: str | None = 'c7d2e8f1a9b3'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        'stoplist_faces',
        sa.Column('id', sa.String(length=32), nullable=False),
        sa.Column('tenant_id', sa.String(length=32), nullable=False),
        sa.Column('note', sa.String(length=200), nullable=False),
        sa.Column('embedding', sa.JSON(), nullable=False),
        sa.Column('photo_jpeg', sa.LargeBinary(), nullable=True),
        sa.Column('source_event_id', sa.String(length=32), nullable=True),
        sa.Column('created_by', sa.String(length=32), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(['tenant_id'], ['tenants.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['created_by'], ['users.id'], ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('id'),
    )
    with op.batch_alter_table('stoplist_faces', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_stoplist_faces_tenant_id'), ['tenant_id'], unique=False)

    op.create_table(
        'employee_faces',
        sa.Column('id', sa.String(length=32), nullable=False),
        sa.Column('employee_id', sa.String(length=32), nullable=False),
        sa.Column('embedding', sa.JSON(), nullable=False),
        sa.Column('photo_jpeg', sa.LargeBinary(), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(['employee_id'], ['employees.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    with op.batch_alter_table('employee_faces', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_employee_faces_employee_id'), ['employee_id'], unique=False)

    with op.batch_alter_table('events', schema=None) as batch_op:
        batch_op.add_column(sa.Column('face_jpeg', sa.LargeBinary(), nullable=True))
        batch_op.add_column(sa.Column('face_embedding', sa.JSON(), nullable=True))
        batch_op.add_column(sa.Column('stoplist_id', sa.String(length=32), nullable=True))
        batch_op.create_foreign_key(
            'fk_events_stoplist_id', 'stoplist_faces', ['stoplist_id'], ['id'], ondelete='SET NULL'
        )


def downgrade() -> None:
    with op.batch_alter_table('events', schema=None) as batch_op:
        batch_op.drop_constraint('fk_events_stoplist_id', type_='foreignkey')
        batch_op.drop_column('stoplist_id')
        batch_op.drop_column('face_embedding')
        batch_op.drop_column('face_jpeg')
    with op.batch_alter_table('employee_faces', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_employee_faces_employee_id'))
    op.drop_table('employee_faces')
    with op.batch_alter_table('stoplist_faces', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_stoplist_faces_tenant_id'))
    op.drop_table('stoplist_faces')
