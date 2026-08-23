from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from database import get_db
from models import AdoptionApplication, Case, Donation, User
from schemas import (
    AdvanceRequest,
    AdoptionOut,
    AssignRequest,
    CaseCreate,
    CaseDetail,
    CaseSummary,
    DonationOut,
    NoteRequest,
)
from services.jwt_service import get_current_user
from services.ws_broadcaster import manager

router = APIRouter(prefix="/cases", tags=["cases"])


def _build_summary(case: Case, reporter: Optional[User], responder: Optional[User]) -> CaseSummary:
    return CaseSummary(
        id=case.id,
        status=case.status,
        severity=case.severity,
        species=case.species,
        locationLabel=case.location_label,
        imageDataUrl=case.image_url,
        probableCondition=case.probable_condition,
        firstAidSteps=case.first_aid_steps,
        estimatedCostInr=case.estimated_cost_inr,
        donatedAmountInr=case.donated_amount_inr or 0,
        notes=case.notes,
        reporterId=case.reporter_id,
        reporterName=reporter.name if reporter else None,
        responderId=case.primary_volunteer_id,
        responderName=responder.name if responder else None,
        createdAt=case.created_at,
    )


async def _get_users_for_case(case: Case, db: AsyncSession):
    reporter = None
    responder = None
    if case.reporter_id:
        r = await db.execute(select(User).where(User.id == case.reporter_id))
        reporter = r.scalar_one_or_none()
    if case.primary_volunteer_id:
        r = await db.execute(select(User).where(User.id == case.primary_volunteer_id))
        responder = r.scalar_one_or_none()
    return reporter, responder


async def _notify():
    await manager.broadcast({"type": "case_update"})


@router.get("", response_model=List[CaseSummary])
async def list_cases(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Case).where(Case.active == True).order_by(Case.created_at.desc())
    )
    cases = result.scalars().all()
    out = []
    for c in cases:
        reporter, responder = await _get_users_for_case(c, db)
        out.append(_build_summary(c, reporter, responder))
    return out


@router.get("/open", response_model=List[CaseSummary])
async def list_open_cases(db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(Case)
        .where(Case.active == True, Case.status != "discharged")
        .order_by(Case.created_at.desc())
    )
    cases = result.scalars().all()
    out = []
    for c in cases:
        reporter, responder = await _get_users_for_case(c, db)
        out.append(_build_summary(c, reporter, responder))
    return out


@router.get("/my", response_model=List[CaseSummary])
async def list_my_cases(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Case)
        .where(
            Case.active == True,
            (Case.reporter_id == current_user.id) | (Case.primary_volunteer_id == current_user.id),
        )
        .order_by(Case.created_at.desc())
    )
    cases = result.scalars().all()
    out = []
    for c in cases:
        reporter, responder = await _get_users_for_case(c, db)
        out.append(_build_summary(c, reporter, responder))
    return out


@router.get("/{case_id}", response_model=CaseDetail)
async def get_case(
    case_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Case).where(Case.id == case_id, Case.active == True))
    case = result.scalar_one_or_none()
    if case is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")

    reporter, responder = await _get_users_for_case(case, db)
    summary = _build_summary(case, reporter, responder)

    # Donations
    d_result = await db.execute(
        select(Donation).where(Donation.case_id == case_id).order_by(Donation.created_at.desc())
    )
    donations_raw = d_result.scalars().all()
    donations = [
        DonationOut(
            id=d.id,
            caseId=d.case_id,
            donorName=d.donor_name,
            amountInr=d.amount_inr,
            message=d.message,
            currency=d.currency,
            status=d.status,
            createdAt=d.created_at,
        )
        for d in donations_raw
    ]

    # Adoptions
    a_result = await db.execute(
        select(AdoptionApplication)
        .where(AdoptionApplication.case_id == case_id)
        .order_by(AdoptionApplication.created_at.desc())
    )
    adoptions_raw = a_result.scalars().all()
    adoptions = [
        AdoptionOut(
            id=a.id,
            caseId=a.case_id,
            applicantName=a.applicant_name,
            contactEmail=a.contact_email,
            reason=a.reason,
            status=a.status,
            notes=a.notes,
            createdAt=a.created_at,
        )
        for a in adoptions_raw
    ]

    return CaseDetail(**summary.model_dump(), donations=donations, adoptions=adoptions)


@router.post("", response_model=CaseSummary, status_code=status.HTTP_201_CREATED)
async def create_case(
    body: CaseCreate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    case = Case(
        title=body.title,
        description=body.description,
        species=body.species,
        location_label=body.locationLabel,
        image_url=body.imageDataUrl,
        severity=body.severity or "mild",
        probable_condition=body.probableCondition,
        first_aid_steps=body.firstAidSteps,
        estimated_cost_inr=body.estimatedCostInr,
        notes=body.notes,
        latitude=body.latitude,
        longitude=body.longitude,
        reporter_id=current_user.id,
        status="reported",
        active=True,
        donated_amount_inr=0,
    )
    db.add(case)
    await db.flush()
    await _notify()
    reporter, responder = await _get_users_for_case(case, db)
    return _build_summary(case, reporter, responder)


@router.post("/{case_id}/assign", response_model=CaseSummary)
async def assign_case(
    case_id: int,
    body: AssignRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Case).where(Case.id == case_id, Case.active == True))
    case = result.scalar_one_or_none()
    if case is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")

    resp_result = await db.execute(select(User).where(User.id == body.responderId, User.active == True))
    responder = resp_result.scalar_one_or_none()
    if responder is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Responder not found")

    case.primary_volunteer_id = body.responderId
    await db.flush()
    await _notify()

    reporter, responder = await _get_users_for_case(case, db)
    return _build_summary(case, reporter, responder)


@router.post("/{case_id}/advance", response_model=CaseSummary)
@router.post("/{case_id}/status", response_model=CaseSummary)
async def advance_case(
    case_id: int,
    body: AdvanceRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Case).where(Case.id == case_id, Case.active == True))
    case = result.scalar_one_or_none()
    if case is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")

    case.status = body.event
    await db.flush()
    await _notify()

    reporter, responder = await _get_users_for_case(case, db)
    return _build_summary(case, reporter, responder)


@router.post("/{case_id}/notes", response_model=CaseSummary)
async def add_note(
    case_id: int,
    body: NoteRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Case).where(Case.id == case_id, Case.active == True))
    case = result.scalar_one_or_none()
    if case is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")

    existing = case.notes or ""
    case.notes = (existing + "\n" + body.text).strip() if existing else body.text
    await db.flush()
    await _notify()

    reporter, responder = await _get_users_for_case(case, db)
    return _build_summary(case, reporter, responder)
