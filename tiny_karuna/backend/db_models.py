from sqlalchemy import Column, Integer, BigInteger, String, Text, Boolean, DateTime, Numeric, ForeignKey, Float
from sqlalchemy.orm import relationship
import datetime
from database import Base

class User(Base):
    __tablename__ = "users"
    __table_args__ = {"schema": "karuna"}
    
    id = Column(BigInteger, primary_key=True, index=True)
    name = Column(String(255), nullable=False)
    email = Column(String(255), unique=True, index=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(50), nullable=False, default="CITIZEN")
    phone_number = Column(String(30))
    location_id = Column(BigInteger, ForeignKey("karuna.locations.id"))
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow)
    active = Column(Boolean, nullable=False, default=True)
    deleted_at = Column(DateTime, nullable=True)

    location = relationship("Location", back_populates="users")
    reported_cases = relationship("RescueCase", back_populates="reporter")

class Location(Base):
    __tablename__ = "locations"
    __table_args__ = {"schema": "karuna"}
    
    id = Column(BigInteger, primary_key=True, index=True)
    label = Column(String(255), nullable=False)
    address_line_1 = Column(String(255))
    address_line_2 = Column(String(255))
    city = Column(String(120))
    state = Column(String(120))
    postal_code = Column(String(30))
    country = Column(String(120), default="India")
    latitude = Column(Numeric(9, 6))
    longitude = Column(Numeric(9, 6))
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    
    users = relationship("User", back_populates="location")

class RescueCase(Base):
    __tablename__ = "cases"
    __table_args__ = {"schema": "karuna"}
    
    id = Column(BigInteger, primary_key=True, index=True)
    title = Column(String(255), nullable=False)
    description = Column(Text)
    status = Column(String(50), nullable=False, default="reported")
    location = Column(String(255))
    reporter_id = Column(BigInteger, ForeignKey("karuna.users.id"))
    animal_type = Column(String(100))
    severity = Column(String(50))
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow)
    
    # Extended fields
    image_url = Column(String(500))
    location_label = Column(String(255))
    latitude = Column(Float)
    longitude = Column(Float)
    species = Column(String(100))
    injury_type = Column(String(100))
    probable_condition = Column(Text)
    first_aid_steps = Column(Text)
    estimated_cost_inr = Column(Integer)
    donated_amount_inr = Column(Integer, default=0)
    notes = Column(Text)
    
    # Associations
    ngo_id = Column(BigInteger, ForeignKey("karuna.ngos.id"), nullable=True)
    primary_volunteer_id = Column(BigInteger, ForeignKey("karuna.volunteers.id"), nullable=True)
    
    reporter = relationship("User", back_populates="reported_cases")
    ngo = relationship("NGO", back_populates="cases")
    primary_volunteer = relationship("Volunteer", back_populates="primary_cases")
    donations = relationship("Donation", back_populates="case")

class NGO(Base):
    __tablename__ = "ngos"
    __table_args__ = {"schema": "karuna"}
    
    id = Column(BigInteger, primary_key=True, index=True)
    name = Column(String(255), nullable=False)
    registration_number = Column(String(100), nullable=False)
    email = Column(String(255))
    phone_number = Column(String(30))
    description = Column(Text)
    verified = Column(Boolean, nullable=False, default=False)
    active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    
    cases = relationship("RescueCase", back_populates="ngo")

class Volunteer(Base):
    __tablename__ = "volunteers"
    __table_args__ = {"schema": "karuna"}
    
    id = Column(BigInteger, primary_key=True, index=True)
    user_id = Column(BigInteger, ForeignKey("karuna.users.id"), nullable=False)
    phone_number = Column(String(30))
    status = Column(String(50), nullable=False, default="AVAILABLE")
    skills = Column(String(255))
    active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    
    user = relationship("User")
    primary_cases = relationship("RescueCase", back_populates="primary_volunteer")

class Veterinarian(Base):
    __tablename__ = "veterinarians"
    __table_args__ = {"schema": "karuna"}
    
    id = Column(BigInteger, primary_key=True, index=True)
    user_id = Column(BigInteger, ForeignKey("karuna.users.id"), nullable=False)
    license_number = Column(String(120), nullable=False)
    clinic_name = Column(String(255))
    specialization = Column(String(120))
    email = Column(String(255))
    phone_number = Column(String(30))
    active = Column(Boolean, nullable=False, default=True)

class Donation(Base):
    __tablename__ = "donations"
    __table_args__ = {"schema": "karuna"}
    
    id = Column(BigInteger, primary_key=True, index=True)
    donor_id = Column(BigInteger, ForeignKey("karuna.users.id"))
    case_id = Column(BigInteger, ForeignKey("karuna.cases.id"))
    amount = Column(Numeric(10, 2), nullable=False)
    currency = Column(String(10), default="INR")
    status = Column(String(50))
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    
    case = relationship("RescueCase", back_populates="donations")
    donor = relationship("User")

class AdoptionApplication(Base):
    __tablename__ = "adoption_applications"
    __table_args__ = {"schema": "karuna"}
    
    id = Column(BigInteger, primary_key=True, index=True)
    case_id = Column(BigInteger, ForeignKey("karuna.cases.id"))
    applicant_id = Column(BigInteger, ForeignKey("karuna.users.id"))
    status = Column(String(50))
    notes = Column(Text)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    
    case = relationship("RescueCase")
    applicant = relationship("User")

class RefreshToken(Base):
    __tablename__ = "refresh_tokens"
    __table_args__ = {"schema": "karuna"}
    
    id = Column(BigInteger, primary_key=True, index=True)
    user_id = Column(BigInteger, ForeignKey("karuna.users.id"), nullable=False)
    token_hash = Column(String(255), nullable=False)
    expires_at = Column(DateTime, nullable=False)
    revoked_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
