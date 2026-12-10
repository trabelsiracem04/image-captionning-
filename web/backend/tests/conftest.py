import pytest
from fastapi.testclient import TestClient

from web.backend.app.main import create_app
from web.backend.app.schemas.caption import CaptionResponse, ModelInfo, WordAttention


class FakeService:
    max_upload_bytes = 1024

    def __init__(self):
        self.error = None
        self.info = ModelInfo(
            checkpoint="fake.pt",
            epoch=1,
            val_bleu1=0.5,
            device="cpu",
            vocab_size=10,
        )

    def model_info(self):
        return self.info

    def caption(self, data, decoder, beam_width, max_length):
        if self.error is not None:
            raise self.error
        return CaptionResponse(
            caption="a dog runs",
            words=[
                WordAttention(token="a", attention=[0.02] * 49),
                WordAttention(token="dog", attention=[0.03] * 49),
            ],
            preview="data:image/jpeg;base64,AAAA",
            decoder=decoder,
            beam_width=beam_width if decoder == "beam" else None,
            max_length=max_length,
            elapsed_ms=12.3,
            model=self.info,
        )


@pytest.fixture
def fake_service():
    return FakeService()


@pytest.fixture
def client(fake_service):
    app = create_app(service=fake_service)
    with TestClient(app) as test_client:
        yield test_client
