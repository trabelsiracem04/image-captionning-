from fastapi import Request

from web.backend.app.services.caption_service import CaptionService


def get_service(request: Request) -> CaptionService:
    return request.app.state.caption_service
