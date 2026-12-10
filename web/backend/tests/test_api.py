from io import BytesIO

from web.backend.app.services.errors import InvalidImageError


def _file(content=b"fake-image", name="sample.jpg"):
    return {"file": (name, BytesIO(content), "image/jpeg")}


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_model_info(client):
    response = client.get("/api/model")
    assert response.status_code == 200
    assert response.json()["checkpoint"] == "fake.pt"


def test_caption_ok(client):
    response = client.post(
        "/api/caption?decoder=beam&beam_width=3&max_length=25",
        files=_file(),
    )
    assert response.status_code == 200
    body = response.json()
    assert body["caption"] == "a dog runs"
    assert len(body["words"][0]["attention"]) == 49
    assert body["preview"].startswith("data:image/jpeg;base64,")
    assert body["decoder"] == "beam"


def test_greedy_omits_beam_width(client):
    response = client.post("/api/caption?decoder=greedy", files=_file())
    assert response.status_code == 200
    assert "beam_width" not in response.json()


def test_invalid_image(client, fake_service):
    fake_service.error = InvalidImageError("bad image")
    response = client.post("/api/caption", files=_file())
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_image"


def test_image_too_large(client):
    payload = b"x" * (client.app.state.caption_service.max_upload_bytes + 5)
    response = client.post("/api/caption", files=_file(payload))
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "image_too_large"


def test_invalid_params(client):
    assert client.post("/api/caption?decoder=foo", files=_file()).status_code == 422
    assert client.post("/api/caption?beam_width=0", files=_file()).status_code == 422
    assert client.post("/api/caption?max_length=99", files=_file()).status_code == 422
