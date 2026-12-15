"""Keep versioned generation configuration and split usage without retaining text."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0007_model_call_details"
down_revision = "0006_vector_indexes"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("model_calls", sa.Column("details", JSONB(), server_default="{}", nullable=False))


def downgrade():
    op.drop_column("model_calls", "details")
