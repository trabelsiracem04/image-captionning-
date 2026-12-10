import time

from web.backend.app.schemas.caption import CaptionResponse, ModelInfo, WordAttention
from web.backend.app.services.errors import ImageTooLargeError, InvalidImageError


class CaptionService:
    def __init__(self, runtime, max_upload_bytes: int):
        self.runtime = runtime
        self.max_upload_bytes = max_upload_bytes

    def model_info(self) -> ModelInfo:
        return self.runtime.info()

    def caption(
        self,
        data: bytes,
        decoder: str,
        beam_width: int,
        max_length: int,
    ) -> CaptionResponse:
        if not data:
            raise InvalidImageError("Uploaded file is empty.")
        if len(data) > self.max_upload_bytes:
            raise ImageTooLargeError(
                f"Image exceeds the {self.max_upload_bytes // (1024 * 1024) or 1} MB limit."
            )

        started = time.perf_counter()
        image = self.runtime.decode_image(data)
        result = self.runtime.caption(image, decoder, beam_width, max_length)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        return CaptionResponse(
            caption=result.caption,
            words=[WordAttention(token=token, attention=row) for token, row in result.words],
            preview=result.preview_data_uri,
            decoder=decoder,
            beam_width=beam_width if decoder == "beam" else None,
            max_length=max_length,
            elapsed_ms=round(elapsed_ms, 1),
            model=self.runtime.info(),
        )
