from fastapi import APIRouter, Request

from app.core.config import get_settings
from app.core.errors import ApiError
from app.core.rate_limit import limiter
from app.schemas.feedback import FeedbackRequest, FeedbackResponse

router = APIRouter(tags=["feedback"])


@router.post("/feedback", response_model=FeedbackResponse, status_code=201)
@limiter.limit(lambda: get_settings().feedback_rate_limit)
async def feedback(request: Request, body: FeedbackRequest) -> FeedbackResponse:
    store = getattr(request.app.state, "feedback", None)
    if store is None:
        raise ApiError(503, "feedback_unavailable", "Feedback is not being collected right now.")
    store.add(body)
    return FeedbackResponse()
