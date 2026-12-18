"""Authenticated experimental inference API; no scheduler activation side effects."""
from typing import Literal
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from prism_ml import alioth
from ..deps import viewer, researcher

router = APIRouter(prefix='/alioth', tags=['alioth'])

class PredictIn(BaseModel):
    family: Literal['A','B','C','D'] = 'C'
    features: dict[str, int | float | str | None] = Field(max_length=32)

@router.get('/models')
def models(_=Depends(viewer)):
    return alioth.catalog()

@router.get('/features')
def features(_=Depends(viewer)):
    try:
        b = alioth.load('A')
        return {'columns':b['input_features'],'target':alioth.TARGET}
    except Exception as e:
        raise HTTPException(503, 'Alioth model unavailable') from e

@router.post('/predict')
def predict(body: PredictIn, _=Depends(researcher)):
    try:
        return alioth.predict(body.family,[body.features])[0]
    except ValueError as e:
        raise HTTPException(422,str(e)) from e
    except Exception as e:
        raise HTTPException(503,'Alioth model unavailable') from e

class CandidateIn(BaseModel):
    node: str = Field(min_length=1, max_length=253)
    eligible: bool
    features: dict[str, int | float | str | None] = Field(max_length=32)

class RankIn(BaseModel):
    family: Literal['A','B','C','D'] = 'C'
    candidates: list[CandidateIn] = Field(min_length=1, max_length=32)

@router.post('/rank')
def rank_candidates(body: RankIn, _=Depends(researcher)):
    from prism_ml.alioth_rank import rank
    try:
        return rank(body.family, [c.model_dump() for c in body.candidates])
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    except Exception as e:
        raise HTTPException(503, 'Alioth model unavailable') from e

# Separate persistent experimental preference, recorded in existing audit table.
from sqlalchemy import select
from sqlalchemy.orm import Session
from prism_core.models import AuditLog
from ..deps import get_db, audit


def selected_family(db):
    value = db.scalar(select(AuditLog.target).where(AuditLog.action == 'alioth.select').order_by(AuditLog.id.desc()).limit(1))
    return value if value in alioth.FAMILIES else 'C'


class SelectionIn(BaseModel):
    family: Literal['A','B','C','D']


@router.get('/selection')
def selection(db: Session = Depends(get_db), _=Depends(viewer)):
    return {'family':selected_family(db),'scope':'experimental','scheduler_compatible':False}


@router.put('/selection')
def select_model(body: SelectionIn, db: Session = Depends(get_db), user=Depends(researcher)):
    try:
        alioth.load(body.family)
    except Exception as e:
        raise HTTPException(503,'Alioth model unavailable') from e
    audit(db,user,'alioth.select',body.family)
    db.commit()
    return {'family':body.family,'scope':'experimental','scheduler_compatible':False}


@router.get('/demo/scenarios')
def demo_scenarios(_=Depends(viewer)):
    from prism_ml.alioth_demo import scenarios
    return [{'id':s['id'],'application':s['application'],'workload':s['workload'],'candidates':s['candidates']} for s in scenarios()]


@router.post('/demo/{scenario_id}')
def demo(scenario_id: int, db: Session = Depends(get_db), _=Depends(researcher)):
    from prism_ml.alioth_demo import replay
    try:
        return replay(selected_family(db),scenario_id)
    except ValueError as e:
        raise HTTPException(422,str(e)) from e
    except Exception as e:
        raise HTTPException(503,'Alioth replay unavailable') from e


class SimulatorPreviewIn(BaseModel):
    scenario_id: int = Field(ge=0)
    assignments: dict[str, str] = Field(min_length=1, max_length=32)
    cpu: float = Field(gt=0, le=16)
    mem_mb: float = Field(gt=0, le=65536)


@router.post('/simulator/preview')
def simulator_preview(body: SimulatorPreviewIn, db: Session = Depends(get_db), _=Depends(researcher)):
    import httpx
    from prism_core.settings import get_settings
    from prism_ml.alioth_sim import preview
    try:
        response = httpx.get(get_settings().simcluster_url.rstrip('/') + '/nodes', timeout=5)
        response.raise_for_status()
        return preview(selected_family(db), body.scenario_id, response.json(), body.assignments, body.cpu, body.mem_mb)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    except Exception as e:
        raise HTTPException(503, 'Simulator or Alioth model unavailable') from e
