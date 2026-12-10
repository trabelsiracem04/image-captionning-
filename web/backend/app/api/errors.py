import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from web.backend.app.services.errors import CaptioningError

logger = logging.getLogger("web")


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(CaptioningError)
    async def handle_captioning_error(request: Request, exc: CaptioningError):
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message}},
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"error": {"code": "internal_error", "message": "Internal server error."}},
        )
