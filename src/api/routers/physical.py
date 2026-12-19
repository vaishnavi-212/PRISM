"""Authenticated GPU candidate preview. Caller supplies capacity eligibility."""
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, StrictBool

from prism_ml.physical.ranking import rank

from ..deps import researcher

router = APIRouter(prefix="/physical", tags=["scheduling"])


class Candidate(BaseModel):
    node: str = Field(min_length=1, max_length=253)
    eligible: StrictBool
    features: dict[str, str | float] = Field(max_length=5)


@router.post("/rank")
def preview(candidates: list[Candidate], _=Depends(researcher)):
    try:
        return rank([c.model_dump() for c in candidates])
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
