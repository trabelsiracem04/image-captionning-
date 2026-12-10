import base64
import io
import threading
from dataclasses import dataclass

import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms

from src.inference.beam_search import beam_search
from src.inference.greedy import greedy_search
from src.inference.loader import build_inference_model, build_transform, load_vocab
from src.utils.config import PROJECT_ROOT, apply_env_overrides, load_config
from src.utils.device import describe_device, get_device
from web.backend.app.schemas.caption import ModelInfo
from web.backend.app.services.errors import InvalidImageError, ModelUnavailableError

ATTENTION_GRID = 7
ATTENTION_CELLS = ATTENTION_GRID * ATTENTION_GRID


@dataclass
class RuntimeCaption:
    caption: str
    words: list[tuple[str, list[float]]]
    preview_data_uri: str


class ModelRuntime:
    def __init__(self, settings):
        settings.validate()
        self.settings = settings
        cfg = load_config(str(settings.config_path))
        apply_env_overrides(cfg)
        self.cfg = cfg
        self.device = get_device(settings.device)
        self.vocab = load_vocab(cfg)

        try:
            self.model, self.checkpoint_info = build_inference_model(
                cfg, self.vocab, str(settings.checkpoint), self.device
            )
        except Exception as exc:
            raise ModelUnavailableError(
                f"Failed to load checkpoint {settings.checkpoint}: {exc}"
            ) from exc

        image_size = cfg.data.image_size
        self.transform = build_transform(cfg)
        self.preview_transform = transforms.Compose(
            [
                transforms.Resize((image_size + 32, image_size + 32)),
                transforms.CenterCrop(image_size),
            ]
        )
        self._lock = threading.Lock()

    def info(self) -> ModelInfo:
        metrics = self.checkpoint_info.get("metrics", {}) if self.checkpoint_info else {}
        try:
            checkpoint = self.settings.checkpoint.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            checkpoint = str(self.settings.checkpoint)
        return ModelInfo(
            checkpoint=checkpoint,
            epoch=self.checkpoint_info.get("epoch") if self.checkpoint_info else None,
            val_bleu1=metrics.get("best_bleu1"),
            device=describe_device(self.device),
            vocab_size=len(self.vocab),
            attention_grid=ATTENTION_GRID,
        )

    def decode_image(self, data: bytes) -> Image.Image:
        try:
            image = Image.open(io.BytesIO(data))
            image.load()
            image = ImageOps.exif_transpose(image).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise InvalidImageError("Uploaded file is not a decodable image.") from exc
        return image

    def _preview(self, image: Image.Image) -> str:
        cropped = self.preview_transform(image)
        buffer = io.BytesIO()
        cropped.save(buffer, format="JPEG", quality=85)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"

    def caption(self, image, decoder, beam_width, max_length) -> RuntimeCaption:
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with self._lock, torch.inference_mode():
            features = self.model.encode(tensor)
            if decoder == "beam":
                result = beam_search(
                    self.model.decoder,
                    features,
                    sos_id=self.vocab.SOS,
                    eos_id=self.vocab.EOS,
                    beam_width=beam_width,
                    max_length=max_length,
                )[0]
            else:
                result = greedy_search(
                    self.model.decoder,
                    features,
                    sos_id=self.vocab.SOS,
                    eos_id=self.vocab.EOS,
                    max_length=max_length,
                )[0]

        special = {self.vocab.PAD, self.vocab.SOS, self.vocab.EOS, self.vocab.UNK}
        words: list[tuple[str, list[float]]] = []
        for token, weights in zip(result.tokens, result.attention):
            if token in special:
                continue
            row = [round(float(value), 6) for value in weights]
            if len(row) != ATTENTION_CELLS:
                continue
            words.append((self.vocab.token_at(token), row))

        return RuntimeCaption(
            caption=" ".join(token for token, _ in words),
            words=words,
            preview_data_uri=self._preview(image),
        )

    def warmup(self) -> None:
        blank = Image.new("RGB", (224, 224), (127, 127, 127))
        self.caption(blank, decoder="greedy", beam_width=1, max_length=5)

    def close(self) -> None:
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
