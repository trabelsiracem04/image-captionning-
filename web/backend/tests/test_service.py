from PIL import Image

from web.backend.app.runtime.model_runtime import RuntimeCaption
from web.backend.app.schemas.caption import ModelInfo
from web.backend.app.services.caption_service import CaptionService
from web.backend.app.services.errors import ImageTooLargeError


class FakeRuntime:
    def __init__(self, words):
        self.words = words
        self.calls = 0

    def info(self):
        return ModelInfo(checkpoint="fake.pt", device="cpu", vocab_size=5)

    def decode_image(self, data):
        return Image.new("RGB", (8, 8))

    def caption(self, image, decoder, beam_width, max_length):
        self.calls += 1
        return RuntimeCaption(
            caption=" ".join(token for token, _ in self.words),
            words=self.words,
            preview_data_uri="data:image/jpeg;base64,AAAA",
        )


def test_maps_words_and_model_info():
    service = CaptionService(FakeRuntime([("a", [0.1] * 49)]), max_upload_bytes=100)
    result = service.caption(b"x", "greedy", 3, 30)
    assert result.caption == "a"
    assert result.words[0].attention[0] == 0.1
    assert result.beam_width is None
    assert result.model.checkpoint == "fake.pt"


def test_rejects_oversize_before_runtime():
    runtime = FakeRuntime([])
    service = CaptionService(runtime, max_upload_bytes=2)
    try:
        service.caption(b"xxx", "greedy", 3, 30)
    except ImageTooLargeError:
        pass
    else:
        raise AssertionError("expected ImageTooLargeError")
    assert runtime.calls == 0
