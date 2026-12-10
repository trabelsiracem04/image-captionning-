# Image Captioning — Show, Attend and Tell

PyTorch implementation of
[*Show, Attend and Tell: Neural Image Caption Generation with Visual Attention*](https://arxiv.org/abs/1502.03044)
(Xu et al., ICLR 2015).

## Architecture

```
Image → CNN Encoder → Spatial Features → Attention → LSTM Decoder → Caption
```

A convolutional encoder extracts spatial feature vectors from the image.
At each decoding step, Bahdanau attention computes a weighted summary
of those features, which conditions the LSTM to predict the next word.

The paper introduces two attention variants: **soft** (deterministic) and
**hard** (stochastic). We implement **soft attention only**.

## Our Implementation vs the Paper

| Component | Paper (Xu et al.) | Our implementation | Rationale |
|---|---|---|---|
| Encoder CNN | VGGnet (14×14×512 =196 regions) | **ResNet50** (7×7×2048 = **49 regions**) | More modern architecture with residual connections |
| Spatial features | 196 annotation vectors | **49 spatial features** | Natural output of ResNet50 layer4 (7×7 grid) |
| Attention | Soft + Hard (stochastic, REINFORCE) | **Soft attention only** | Hard attention adds training complexity; soft is sufficient |
| Vocab size | Capped at 10,000 | **19,687** (min_freq=1, no cap) | Preserve rare words in Flickr30k |
| Output layer | Deep output: L_o(Ey + L_h h + L_z z) | **fc(dropout(h))** | Simpler, effective for our dataset size |
| BatchNorm | Not used | **Added on embedding + context** | Stabilizes training |
| Optimizer | Adam | **AdamW** | Decoupled weight decay, better generalization |
| Grad clipping | Not mentioned | **clip_grad_norm at 5.0** | Stabilizes LSTM training |
| BLEU evaluation | Without brevity penalty | **With brevity penalty** | Standard NLTK implementation |
| Doubly stochastic λ | Regularization term included | **Implemented** (`attention_reg=0.1`, mean-reduced) | Kept O(1) so the penalty nudges attention without swamping caption loss |
| Xavier init | Not specified | **Used on attention layers** | Better initialization than default |
| LR scheduling | None (Adam adaptive only) | **ReduceLROnPlateau** | Monitors val BLEU, reduces on plateau |
| Early stopping | BLEU (likely BLEU-4) | **BLEU-1** | Faster feedback, simpler to track |

## Dataset

Flickr30k: 31,783 images × 5 captions each.

| Split | Images |
|---|---|
| Train | 29,783 |
| Val | 1,000 |
| Test | 1,000 |

Tokenization: Unicode NFKC normalization, curly-quote mapping, lowercasing.

## Project Structure

```
image_captionning/
├── configs/config.yaml          training & model config
├── src/
│   ├── models/
│   │   ├── encoder.py           ResNet50 CNN encoder
│   │   ├── attention.py         Bahdanau additive attention
│   │   ├── decoder.py           LSTM decoder with β-gating
│   │   └── caption_model.py     end-to-end model
│   ├── data/
│   │   ├── dataset.py           ImageCaptioningDataset
│   │   ├── vocabulary.py        word ↔ index mapping
│   │   ├── tokenizer.py         text normalization & tokenization
│   │   ├── transforms.py        image preprocessing
│   │   └── split.py             train/val/test splitting
│   ├── training/
│   │   ├── trainer.py           training loop, regularization, health-gated checkpoints
│   │   ├── losses.py            masked CE, doubly-stochastic + entropy-band terms
│   │   ├── validate.py          validation, BLEU + attention-health metrics
│   │   └── attention_metrics.py entropy, ratio + max-weight health metrics
│   ├── inference/
│   │   ├── loader.py            shared vocab/model/transform loading
│   │   ├── greedy.py            greedy search decoding
│   │   └── beam_search.py       beam search decoding
│   ├── evaluation/
│   │   └── metrics.py           BLEU-1..4 scores
│   └── utils/
│       ├── config.py            YAML config + env overrides
│       ├── checkpoints.py       backward-compatible save/load + model config
│       ├── logging.py           file + console logging
│       ├── device.py            GPU/CPU detection
│       └── seeds.py             reproducibility
├── tests/                       126 unit tests
├── scripts/
│   ├── smoke_stage1.py          GPU smoke gate
│   ├── make_kaggle_bundle.py    Kaggle data + code bundles
│   ├── cache_features.py        cache frozen encoder features
│   ├── train_repair.py          decoder-only attention repair experiment
│   ├── attention_report.py      BLEU + attention-health report
│   └── run_web.ps1              start backend + frontend together
├── kaggle/
│   ├── stage1_training.py       notebook runner
│   └── README.md                Kaggle deployment guide
├── web/
│   ├── backend/                 FastAPI service (api → services → runtime)
│   └── frontend/                React + TypeScript + Tailwind UI
└── train.py                     main CLI entry point
```

## Model

### Encoder

- ResNet50 pretrained on ImageNet (IMAGENET1K_V2)
- Extracts spatial features from layer4: `[B, 3, 224, 224]` → `[B, 49, 2048]`
- Stage 1: frozen. Stage 2: unfreeze layer4

### Attention

Soft attention distributes probability over the encoder's 49 spatial regions. The
scorer is selected by `model.attention_score` in `configs/config.yaml`:

- `additive` (legacy/default): Bahdanau scoring,
  `e_ti = v^T tanh(W_a a_i + U_a h_{t-1})`.
- `dot`: scaled dot-product scoring,
  `e_ti = (W_q h) · (W_k a_i) / sqrt(d)`, without a saturating `tanh`.

`model.attention_norm: layernorm` applies LayerNorm to region features before
they are scored; the context remains a weighted sum of the original features.
These options are supported in code, but the shipped `best_Stage2.pt` uses
additive attention without LayerNorm. Changing YAML alone does not convert or
repair a checkpoint. New checkpoints store `model_config` and `arch_version` so
the inference loader reconstructs the saved architecture.

### Attention health

`src/training/attention_metrics.py` measures three properties of generated
attention maps. For a uniform distribution over 49 cells, entropy is `ln 49 =
3.8918`, the max/min ratio is `1`, and the maximum weight is about `0.0204`.
The default health gate requires entropy `<= 3.0`, median max/min ratio `>= 3`,
and mean maximum weight `<= 0.7` (rejecting near-one-hot collapse). Training
can also apply a two-sided entropy-band penalty and doubly-stochastic
regularization; the checkpoint health gate is disabled by default.

Measured validation results for the shipped `checkpoints/best_Stage2.pt`:

| BLEU-1 | Entropy | Median ratio | Mean max weight | Saturated tanh units |
|---:|---:|---:|---:|---:|
| 0.6144 | 3.8918 | 1.0187 | 0.0206 | 95.66% |

This checkpoint's attention is effectively uniform and fails the health gate.
A two-epoch LayerNorm repair trial reduced saturation and made the map less flat,
but scored BLEU-1 0.5936 and still failed the entropy gate; it is experimental
and is not the checkpoint used by the app. Use `scripts/attention_report.py` to
measure a checkpoint:

```powershell
.venv\Scripts\python.exe scripts\attention_report.py --checkpoint checkpoints\best_Stage2.pt --limit 1000
```

### Decoder

- LSTMCell, input = `[embedding(word), context_bn(context)]`
- β gating: `β_t = sigmoid(f_β(h_{t-1}))`, context = β × context
- Init: h_0, c_0 from mean spatial features via linear layers
- Output: `fc(dropout(h))` → vocab logits
- ~24.3M parameters total

## Training

| Param | Value |
|---|---|
| Batch size | 32 |
| Epochs | 10 |
| LR (decoder) | 1e-3 |
| LR (CNN, Stage 2) | 1e-5 |
| Optimizer | AdamW |
| Grad clip | 5.0 |
| Dropout | 0.5 |
| Early stopping | patience 3, monitor val BLEU-1 |
| Checkpoints | `best.pt` (best val BLEU or gate-qualified best), `last.pt` |
| Doubly-stochastic attention reg | 0.1, mean-reduced |
| Entropy-band penalty | weight 0.05, band `[2.5, 3.2]` nats |
| Attention health gate | Off by default; entropy `<= 3.0`, median ratio `>= 3.0`, mean max weight `<= 0.7` |

### Two-stage training

**Stage 1** — Encoder frozen, train decoder + attention only
- LR: 1e-3 (decoder), epochs: 10
- Best val BLEU-1: 0.6050

**Stage 2** — Unfreeze layer4, lower LR for encoder
- LR: 1e-4 (decoder), 1e-5 (encoder), epochs: 10
- Best val BLEU-1: 0.6143

## Quickstart (Local)

```bash
# 1. Install
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 2. Place Flickr30k data
#    data/Images/     ← 31,783 .jpg files
#    data/captions.txt

# 3. Train
python train.py --config configs/config.yaml --epochs 10 --tag stage1

# 4. Checkpoints saved to checkpoints/
```

## Web UI (local)

A local web interface to caption an image and inspect the decoder's attention.

**Prerequisites**

- `checkpoints/best_Stage2.pt` present (or set `IMG_CAP_CHECKPOINT`)
- Backend dependencies: `pip install -r web/backend/requirements.txt`
- Frontend dependencies: `cd web/frontend && npm install`

**Backend** (from the repo root):

```powershell
.venv\Scripts\python.exe -m uvicorn web.backend.app.main:app `
  --host 127.0.0.1 --port 8000 `
  --reload --reload-dir web/backend/app --reload-dir src
```

API docs: <http://127.0.0.1:8000/docs>

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | liveness + device |
| `GET /api/model` | checkpoint, epoch, val BLEU-1, vocab size |
| `POST /api/caption` | multipart `file` + `decoder`, `beam_width`, `max_length` |

**Frontend — development** (second terminal):

```powershell
cd web/frontend
npm run dev
```

Open <http://localhost:5173> (Vite proxies `/api` to port 8000).

**Frontend — production** (single server):

```powershell
cd web/frontend; npm run build; cd ../..
.venv\Scripts\python.exe -m uvicorn web.backend.app.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000> — FastAPI serves the built SPA.

**Configuration**

| Env var | Default |
|---|---|
| `IMG_CAP_CONFIG` | `configs/config.yaml` |
| `IMG_CAP_CHECKPOINT` | `checkpoints/best_Stage2.pt` |
| `IMG_CAP_DEVICE` | `auto` |
| `WEB_MAX_UPLOAD_MB` | `10` |
| `WEB_HOST` / `WEB_PORT` | `127.0.0.1` / `8000` |
| `WEB_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` |

Or run both processes with `scripts/run_web.ps1`.

> **Note on attention:** the shipped `checkpoints/best_Stage2.pt` produces
> effectively uniform attention (entropy `3.8918`, median max/min ratio `1.0187`,
> mean maximum weight `0.0206`; uniform over 49 cells is `1/49 ≈ 0.0204`). The
> 7×7 overlay is contrast-stretched and must not be interpreted as a localized gaze.
> The checkpoint's validation BLEU-1 is `0.6144`, but that score does not guarantee
> accurate captions for individual images. `/api/model` reports health metrics when
> the checkpoint contains them; legacy checkpoints may return `null`.

## Kaggle

```bash
# Build bundles
python scripts/make_kaggle_bundle.py --code
python scripts/make_kaggle_bundle.py --data
python scripts/make_kaggle_bundle.py --data --upload-data

# Upload data to Kaggle
# Create notebook, paste kaggle/stage1_training.py
# Set GPU: T4 x2, Internet: off
```

See [`kaggle/README.md`](kaggle/README.md) for full instructions.

## Verification

- **126/126** unit tests passing (`pytest tests/ -q`)
- **GPU smoke gate**: 100 images, 2 epochs, loss decreasing, BLEU improving

## Results

Test set metrics on Flickr30k (1,000 images):

| Metric | Stage 1 | Stage 2 |
|---|---|---|
| BLEU-1 | 0.6166 | **0.6227** |
| BLEU-2 | 0.3160 | **0.3292** |
| BLEU-3 | 0.1490 | **0.1640** |
| BLEU-4 | 0.0727 | **0.0849** |

Stage 2 (fine-tuned encoder) improves over Stage 1 across all BLEU metrics.
