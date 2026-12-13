"""record each incident's Telegram deliveries, and who reviewed it in Telegram

Revision ID: c7d2e8f1a9b3
Revises: b4f1c2d3e5a6
Create Date: 2026-12-13 10:00:00.000000

Before this, nothing recorded whether an incident actually reached Telegram;
the panel showed where it *would* go under the current settings. Existing
incidents get no log (unknown). ``reviewed_via`` names whoever pressed
"Подтвердить" / "Ложная тревога" in the Telegram alerts group.
"""
from __future__ import annotations

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = 'c7d2e8f1a9b3'
down_revision: str | None = 'b4f1c2d3e5a6'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table('events', schema=None) as batch_op:
        batch_op.add_column(sa.Column('telegram_log', sa.JSON(), nullable=True))
        batch_op.add_column(sa.Column('reviewed_via', sa.String(length=200), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table('events', schema=None) as batch_op:
        batch_op.drop_column('reviewed_via')
        batch_op.drop_column('telegram_log')
