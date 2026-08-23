from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from database import get_db
from models import Case, Donation
from schemas import DonationCreate, DonationOut
from services.jwt_service import get_current_user
from models import User

router = APIRouter(prefix="/donations", tags=["donations"])


@router.get("", response_model=List[DonationOut])
async def list_all_donations(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Donation).order_by(Donation.created_at.desc()))
    donations = result.scalars().all()
    return [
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
        for d in donations
    ]


@router.get("/case/{case_id}", response_model=List[DonationOut])
async def list_case_donations(case_id: int, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(Donation).where(Donation.case_id == case_id).order_by(Donation.created_at.desc())
    )
    donations = result.scalars().all()
    return [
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
        for d in donations
    ]


@router.post("/case/{case_id}", response_model=DonationOut, status_code=status.HTTP_201_CREATED)
async def create_donation(
    case_id: int,
    body: DonationCreate,
    db: AsyncSession = Depends(get_db),
):
    case_result = await db.execute(select(Case).where(Case.id == case_id, Case.active == True))
    case = case_result.scalar_one_or_none()
    if case is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")

    donation = Donation(
        case_id=case_id,
        donor_name=body.donorName,
        amount_inr=body.amountInr,
        message=body.message,
        currency="INR",
        status="completed",
    )
    db.add(donation)

    # Update donated total on case
    case.donated_amount_inr = (case.donated_amount_inr or 0) + body.amountInr

    await db.flush()

    return DonationOut(
        id=donation.id,
        caseId=donation.case_id,
        donorName=donation.donor_name,
        amountInr=donation.amount_inr,
        message=donation.message,
        currency=donation.currency,
        status=donation.status,
        createdAt=donation.created_at,
    )
