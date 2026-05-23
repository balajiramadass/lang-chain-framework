from fastapi import APIRouter, HTTPException
from app.models.schemas import FeedbackRequest, CustomerFeedback
from app.services.llm_service import process_feedback

router = APIRouter()

@router.post("/extract", response_model=CustomerFeedback)
async def extract_feedback(request: FeedbackRequest):
    try:
        result = process_feedback(request.raw_text, request.provider)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))