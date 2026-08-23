"""initial schema

Revision ID: 001
Revises: 
Create Date: 2024-01-01 00:00:00.000000

"""
from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Create users table
    op.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id BIGSERIAL PRIMARY KEY,
            name VARCHAR(255) NOT NULL,
            email VARCHAR(255) NOT NULL UNIQUE,
            password_hash VARCHAR(255) NOT NULL,
            role VARCHAR(50) NOT NULL DEFAULT 'CITIZEN',
            phone_number VARCHAR(50),
            email_verified BOOLEAN NOT NULL DEFAULT TRUE,
            active BOOLEAN NOT NULL DEFAULT TRUE,
            deleted_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
    """)

    # Create cases table
    op.execute("""
        CREATE TABLE IF NOT EXISTS cases (
            id BIGSERIAL PRIMARY KEY,
            title VARCHAR(255),
            description TEXT,
            status VARCHAR(50) NOT NULL DEFAULT 'reported',
            location VARCHAR(500),
            reporter_id BIGINT REFERENCES users(id),
            primary_volunteer_id BIGINT REFERENCES users(id),
            animal_type VARCHAR(100),
            severity VARCHAR(50) NOT NULL DEFAULT 'mild',
            payload_json TEXT,
            location_label VARCHAR(500),
            latitude DOUBLE PRECISION,
            longitude DOUBLE PRECISION,
            species VARCHAR(100),
            injury_type VARCHAR(255),
            probable_condition TEXT,
            first_aid_steps TEXT,
            estimated_cost_inr INTEGER,
            donated_amount_inr INTEGER NOT NULL DEFAULT 0,
            notes TEXT,
            image_url TEXT,
            active BOOLEAN NOT NULL DEFAULT TRUE,
            deleted_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
    """)

    # Create donations table
    op.execute("""
        CREATE TABLE IF NOT EXISTS donations (
            id BIGSERIAL PRIMARY KEY,
            case_id BIGINT NOT NULL REFERENCES cases(id),
            donor_id BIGINT REFERENCES users(id),
            donor_name VARCHAR(255),
            amount_inr INTEGER NOT NULL,
            message TEXT,
            currency VARCHAR(10) NOT NULL DEFAULT 'INR',
            status VARCHAR(50) NOT NULL DEFAULT 'completed',
            payment_reference VARCHAR(255),
            payment_provider VARCHAR(100),
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
    """)

    # Create adoption_applications table
    op.execute("""
        CREATE TABLE IF NOT EXISTS adoption_applications (
            id BIGSERIAL PRIMARY KEY,
            case_id BIGINT NOT NULL REFERENCES cases(id),
            applicant_id BIGINT,
            applicant_name VARCHAR(255),
            contact_email VARCHAR(255),
            reason TEXT,
            status VARCHAR(50) NOT NULL DEFAULT 'pending',
            notes TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
    """)

    # Create refresh_tokens table
    op.execute("""
        CREATE TABLE IF NOT EXISTS refresh_tokens (
            id BIGSERIAL PRIMARY KEY,
            user_id BIGINT NOT NULL REFERENCES users(id),
            token_hash VARCHAR(255) NOT NULL UNIQUE,
            expires_at TIMESTAMPTZ NOT NULL,
            revoked_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
    """)

    # Create indexes
    op.execute("CREATE INDEX IF NOT EXISTS idx_cases_reporter_id ON cases(reporter_id)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_cases_status ON cases(status)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_cases_active ON cases(active)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_donations_case_id ON donations(case_id)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_adoption_applications_case_id ON adoption_applications(case_id)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_refresh_tokens_user_id ON refresh_tokens(user_id)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_users_email ON users(email)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS refresh_tokens CASCADE")
    op.execute("DROP TABLE IF EXISTS adoption_applications CASCADE")
    op.execute("DROP TABLE IF EXISTS donations CASCADE")
    op.execute("DROP TABLE IF EXISTS cases CASCADE")
    op.execute("DROP TABLE IF EXISTS users CASCADE")
