from fastapi import APIRouter,HTTPException
from .models import EvaluationRequest,DecisionRequest
from .evaluator import list_challengers,list_releases,launch,status,decide
router=APIRouter(prefix='/api/model-evaluation',tags=['model-evaluation'])
@router.get('/challengers')
def challengers():return list_challengers()
@router.get('/releases')
def releases():return list_releases()
@router.post('/evaluations')
def evaluate(body:EvaluationRequest):
    try:return launch(body.challenger_run_id,body.release_id,body.imgsz,body.batch,body.device,body.policy.model_dump())
    except Exception as e:raise HTTPException(409,str(e))
@router.get('/evaluations/{evaluation_id}')
def evaluation_status(evaluation_id:str):
    try:return status(evaluation_id)
    except FileNotFoundError:raise HTTPException(404,'Evaluation not found')
@router.post('/decisions')
def decision(body:DecisionRequest):
    try:return decide(body.evaluation_id,body.decision,body.note)
    except Exception as e:raise HTTPException(409,str(e))
