from typing import Literal

from pydantic import BaseModel, Field


class ModelInfo(BaseModel):
    checkpoint: str
    epoch: int | None = None
    val_bleu1: float | None = None
    device: str
    vocab_size: int
    attention_grid: int = 7
    decoders: list[str] = Field(default_factory=lambda: ["greedy", "beam"])


class WordAttention(BaseModel):
    token: str
    attention: list[float]


class CaptionResponse(BaseModel):
    caption: str
    words: list[WordAttention]
    preview: str
    decoder: Literal["greedy", "beam"]
    beam_width: int | None = None
    max_length: int
    elapsed_ms: float
    model: ModelInfo


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    model_loaded: bool
    device: str
