from fastapi import APIRouter, Depends

from web.backend.app.api.deps import get_service
from web.backend.app.schemas.caption import HealthResponse, ModelInfo
from web.backend.app.services.caption_service import CaptionService

router = APIRouter(prefix="/api", tags=["meta"])


@router.get("/health", response_model=HealthResponse)
def health(service: CaptionService = Depends(get_service)):
    info = service.model_info()
    return HealthResponse(model_loaded=True, device=info.device)


@router.get("/model", response_model=ModelInfo)
def model_info(service: CaptionService = Depends(get_service)):
    return service.model_info()
