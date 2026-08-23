from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from database import get_db
from models import AdoptionApplication, Case, User
from schemas import AdoptionApply, AdoptionOut, AdoptionUpdate
from services.jwt_service import get_current_user

router = APIRouter(prefix="/adoptions", tags=["adoptions"])


def _to_out(a: AdoptionApplication) -> AdoptionOut:
    return AdoptionOut(
        id=a.id,
        caseId=a.case_id,
        applicantName=a.applicant_name,
        contactEmail=a.contact_email,
        reason=a.reason,
        status=a.status,
        notes=a.notes,
        createdAt=a.created_at,
    )


@router.get("/case/{case_id}", response_model=List[AdoptionOut])
async def list_adoptions(
    case_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(AdoptionApplication)
        .where(AdoptionApplication.case_id == case_id)
        .order_by(AdoptionApplication.created_at.desc())
    )
    return [_to_out(a) for a in result.scalars().all()]


@router.post("/case/{case_id}/apply", response_model=AdoptionOut, status_code=status.HTTP_201_CREATED)
async def apply_for_adoption(
    case_id: int,
    body: AdoptionApply,
    db: AsyncSession = Depends(get_db),
):
    case_result = await db.execute(select(Case).where(Case.id == case_id, Case.active == True))
    if case_result.scalar_one_or_none() is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")

    application = AdoptionApplication(
        case_id=case_id,
        applicant_name=body.applicantName,
        contact_email=body.contact,
        reason=body.reason,
        status="pending",
    )
    db.add(application)
    await db.flush()
    return _to_out(application)


@router.put("/{adoption_id}", response_model=AdoptionOut)
async def update_adoption(
    adoption_id: int,
    body: AdoptionUpdate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(AdoptionApplication).where(AdoptionApplication.id == adoption_id)
    )
    application = result.scalar_one_or_none()
    if application is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Adoption application not found")

    application.status = body.status
    await db.flush()
    return _to_out(application)
