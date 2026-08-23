from typing import List

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from database import get_db
from models import User
from schemas import ResponderOut
from services.jwt_service import get_current_user

router = APIRouter(prefix="/users", tags=["users"])


@router.get("/responders", response_model=List[ResponderOut])
async def list_responders(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(User)
        .where(
            User.active == True,
            User.role.in_(["VOLUNTEER", "VET", "ADMIN", "RESPONDER"]),
        )
        .order_by(User.name)
    )
    users = result.scalars().all()
    return [ResponderOut(id=u.id, name=u.name, email=u.email, role=u.role) for u in users]
