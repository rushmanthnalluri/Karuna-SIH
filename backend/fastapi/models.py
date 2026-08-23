from datetime import datetime
from sqlalchemy import (
    BigInteger, Boolean, Column, DateTime, Double,
    ForeignKey, Integer, String, Text, func,
)
from database import Base


class User(Base):
    __tablename__ = "users"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    name = Column(String(255), nullable=False)
    email = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(50), nullable=False, default="CITIZEN")
    phone_number = Column(String(50), nullable=True)
    email_verified = Column(Boolean, nullable=False, default=True)
    active = Column(Boolean, nullable=False, default=True)
    deleted_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class Case(Base):
    __tablename__ = "cases"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    title = Column(String(255), nullable=True)
    description = Column(Text, nullable=True)
    status = Column(String(50), nullable=False, default="reported")
    location = Column(String(500), nullable=True)
    reporter_id = Column(BigInteger, ForeignKey("users.id"), nullable=True)
    primary_volunteer_id = Column(BigInteger, ForeignKey("users.id"), nullable=True)
    animal_type = Column(String(100), nullable=True)
    severity = Column(String(50), nullable=False, default="mild")
    payload_json = Column(Text, nullable=True)
    location_label = Column(String(500), nullable=True)
    latitude = Column(Double, nullable=True)
    longitude = Column(Double, nullable=True)
    species = Column(String(100), nullable=True)
    injury_type = Column(String(255), nullable=True)
    probable_condition = Column(Text, nullable=True)
    first_aid_steps = Column(Text, nullable=True)
    estimated_cost_inr = Column(Integer, nullable=True)
    donated_amount_inr = Column(Integer, nullable=False, default=0)
    notes = Column(Text, nullable=True)
    image_url = Column(Text, nullable=True)
    active = Column(Boolean, nullable=False, default=True)
    deleted_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)


class Donation(Base):
    __tablename__ = "donations"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    case_id = Column(BigInteger, ForeignKey("cases.id"), nullable=False, index=True)
    donor_id = Column(BigInteger, ForeignKey("users.id"), nullable=True)
    donor_name = Column(String(255), nullable=True)
    amount_inr = Column(Integer, nullable=False)
    message = Column(Text, nullable=True)
    currency = Column(String(10), nullable=False, default="INR")
    status = Column(String(50), nullable=False, default="completed")
    payment_reference = Column(String(255), nullable=True)
    payment_provider = Column(String(100), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)


class AdoptionApplication(Base):
    __tablename__ = "adoption_applications"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    case_id = Column(BigInteger, ForeignKey("cases.id"), nullable=False, index=True)
    applicant_id = Column(BigInteger, nullable=True)
    applicant_name = Column(String(255), nullable=True)
    contact_email = Column(String(255), nullable=True)
    reason = Column(Text, nullable=True)
    status = Column(String(50), nullable=False, default="pending")
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)


class RefreshToken(Base):
    __tablename__ = "refresh_tokens"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    user_id = Column(BigInteger, ForeignKey("users.id"), nullable=False, index=True)
    token_hash = Column(String(255), unique=True, nullable=False)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    revoked_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
