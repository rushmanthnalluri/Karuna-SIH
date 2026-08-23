from __future__ import annotations
from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, EmailStr, field_validator


# ── Auth ─────────────────────────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    name: str
    email: str
    password: str
    role: Optional[str] = None
    phone: Optional[str] = None


class LoginRequest(BaseModel):
    email: str
    password: str


class RefreshRequest(BaseModel):
    refreshToken: str


class AuthResponse(BaseModel):
    token: str
    refreshToken: str
    userId: int
    name: str
    email: str
    role: str


class TokenPair(BaseModel):
    token: str
    refreshToken: str


# ── Donations ─────────────────────────────────────────────────────────────────

class DonationCreate(BaseModel):
    donorName: str
    amountInr: int
    message: Optional[str] = None


class DonationOut(BaseModel):
    id: int
    caseId: int
    donorName: Optional[str]
    amountInr: int
    message: Optional[str]
    currency: str
    status: str
    createdAt: datetime

    class Config:
        from_attributes = True


# ── Adoptions ─────────────────────────────────────────────────────────────────

class AdoptionApply(BaseModel):
    applicantName: str
    contact: str
    reason: str


class AdoptionUpdate(BaseModel):
    status: str


class AdoptionOut(BaseModel):
    id: int
    caseId: int
    applicantName: Optional[str]
    contactEmail: Optional[str]
    reason: Optional[str]
    status: str
    notes: Optional[str]
    createdAt: datetime

    class Config:
        from_attributes = True


# ── Cases ─────────────────────────────────────────────────────────────────────

class CaseCreate(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None
    species: Optional[str] = None
    locationLabel: Optional[str] = None
    imageDataUrl: Optional[str] = None
    severity: Optional[str] = "mild"
    probableCondition: Optional[str] = None
    firstAidSteps: Optional[str] = None
    estimatedCostInr: Optional[int] = None
    notes: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None


class AssignRequest(BaseModel):
    responderId: int


class AdvanceRequest(BaseModel):
    event: str


class NoteRequest(BaseModel):
    text: str


class CaseSummary(BaseModel):
    id: int
    status: str
    severity: str
    species: Optional[str]
    locationLabel: Optional[str]
    imageDataUrl: Optional[str]
    probableCondition: Optional[str]
    firstAidSteps: Optional[str]
    estimatedCostInr: Optional[int]
    donatedAmountInr: int
    notes: Optional[str]
    reporterId: Optional[int]
    reporterName: Optional[str]
    responderId: Optional[int]
    responderName: Optional[str]
    createdAt: datetime

    class Config:
        from_attributes = True


class CaseDetail(CaseSummary):
    donations: List[DonationOut] = []
    adoptions: List[AdoptionOut] = []


# ── Users ─────────────────────────────────────────────────────────────────────

class ResponderOut(BaseModel):
    id: int
    name: str
    email: str
    role: str

    class Config:
        from_attributes = True


# ── AI ────────────────────────────────────────────────────────────────────────

class TriageRequest(BaseModel):
    imageDataUrl: Optional[str] = None
    description: Optional[str] = None
    species: Optional[str] = None
    locationLabel: Optional[str] = None


class TriageResponse(BaseModel):
    severity: str
    probableCondition: str
    firstAidSteps: List[str]
    confidence: float


class PainIndexRequest(BaseModel):
    species: str
    gcps1: int
    gcps2: int
    gcps3: int
    gcps4: int
    weight: Optional[float] = None
    temperature: Optional[float] = None
    heartRate: Optional[int] = None


class PainIndexResponse(BaseModel):
    painLevel: str
    confidence: float
    advice: str
