import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles

from web.backend.app.api.errors import register_exception_handlers
from web.backend.app.api.routes import caption, meta
from web.backend.app.runtime.model_runtime import ModelRuntime
from web.backend.app.services.caption_service import CaptionService
from web.backend.app.settings import Settings

logger = logging.getLogger("web")
FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"


def create_app(settings: Settings | None = None, service: CaptionService | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if service is None:
            logger.info("Loading vocabulary and checkpoint...")
            runtime = ModelRuntime(settings)
            runtime.warmup()
            app.state.runtime = runtime
            app.state.caption_service = CaptionService(runtime, settings.max_upload_bytes)
            logger.info("Model ready on %s", app.state.caption_service.model_info().device)
        else:
            app.state.runtime = None
            app.state.caption_service = service
        try:
            yield
        finally:
            runtime = getattr(app.state, "runtime", None)
            if runtime is not None:
                runtime.close()

    app = FastAPI(title="Image Captioning API", version="1.0.0", lifespan=lifespan)
    app.add_middleware(GZipMiddleware, minimum_size=500)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["*"],
        allow_headers=["*"],
    )
    register_exception_handlers(app)
    app.include_router(caption.router)
    app.include_router(meta.router)

    if FRONTEND_DIST.exists():
        app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")

    return app


app = create_app()
