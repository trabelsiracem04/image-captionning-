import asyncio
from typing import Literal

from fastapi import APIRouter, Depends, File, Query, UploadFile

from web.backend.app.api.deps import get_service
from web.backend.app.schemas.caption import CaptionResponse
from web.backend.app.services.caption_service import CaptionService
from web.backend.app.services.errors import ImageTooLargeError

router = APIRouter(prefix="/api", tags=["caption"])


@router.post("/caption", response_model=CaptionResponse, response_model_exclude_none=True)
async def caption_image(
    file: UploadFile = File(...),
    decoder: Literal["greedy", "beam"] = Query("beam"),
    beam_width: int = Query(3, ge=1, le=5),
    max_length: int = Query(30, ge=10, le=40),
    service: CaptionService = Depends(get_service),
):
    data = await file.read(service.max_upload_bytes + 1)
    if len(data) > service.max_upload_bytes:
        raise ImageTooLargeError(
            f"Image exceeds the {service.max_upload_bytes // (1024 * 1024) or 1} MB limit."
        )
    return await asyncio.to_thread(service.caption, data, decoder, beam_width, max_length)
