import os
from dataclasses import dataclass
from pathlib import Path

from src.utils.config import PROJECT_ROOT

DEFAULT_CONFIG = "configs/config.yaml"
DEFAULT_CHECKPOINT = "checkpoints/best_Stage2.pt"


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class Settings:
    config_path: Path
    checkpoint: Path
    device: str
    max_upload_bytes: int
    cors_origins: tuple[str, ...]
    host: str
    port: int

    @classmethod
    def from_env(cls) -> "Settings":
        max_mb = float(_env("WEB_MAX_UPLOAD_MB", "10"))
        origins = tuple(
            origin.strip()
            for origin in _env(
                "WEB_CORS_ORIGINS",
                "http://localhost:5173,http://127.0.0.1:5173",
            ).split(",")
            if origin.strip()
        )
        return cls(
            config_path=_project_path(_env("IMG_CAP_CONFIG", DEFAULT_CONFIG)),
            checkpoint=_project_path(_env("IMG_CAP_CHECKPOINT", DEFAULT_CHECKPOINT)),
            device=_env("IMG_CAP_DEVICE", "auto"),
            max_upload_bytes=int(max_mb * 1024 * 1024),
            cors_origins=origins,
            host=_env("WEB_HOST", "127.0.0.1"),
            port=int(_env("WEB_PORT", "8000")),
        )

    def validate(self) -> None:
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config not found: {self.config_path}")
        if not self.checkpoint.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {self.checkpoint}. "
                "Set IMG_CAP_CHECKPOINT or copy best_Stage2.pt into checkpoints/."
            )
