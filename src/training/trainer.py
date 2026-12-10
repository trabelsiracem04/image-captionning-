import time

import torch
import torch.nn.utils as nn_utils

from src.training.attention_metrics import is_healthy
from src.training.losses import (
    attention_entropy_band,
    captioning_loss,
    doubly_stochastic_reg,
)
from src.training.validate import validate_captions
from src.utils.checkpoints import model_arch_config, checkpoint_paths, save_checkpoint, load_checkpoint


class Trainer:
    """Stage-1/2 trainer: optionally frozen CNN, decoder + attention trained."""

    def __init__(
        self,
        cfg,
        model,
        vocab,
        device,
        train_loader,
        val_loader=None,
        references_by_id=None,
        checkpoints_dir=None,
        logger=None,
        stage=None,
    ):
        self.cfg = cfg
        self.model = model
        self.vocab = vocab
        self.device = device
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.references_by_id = references_by_id or {}
        self.checkpoints_dir = checkpoints_dir
        self.logger = logger
        self.stage = stage if stage is not None else (2 if cfg.training.fine_tune else 1)
        self.model_config = model_arch_config(cfg)

        training = cfg.training
        self.attention_reg = getattr(training, "attention_reg", 0.1)
        self.attention_reg_reduce = getattr(training, "attention_reg_reduce", "mean")
        self.attention_entropy_weight = getattr(training, "attention_entropy_weight", 0.0)
        self.attention_entropy_low = getattr(training, "attention_entropy_low", 2.5)
        self.attention_entropy_high = getattr(training, "attention_entropy_high", 3.2)
        self.attention_gate = bool(getattr(training, "attention_gate", False))
        self.attention_gate_max_entropy = getattr(training, "attention_gate_max_entropy", 3.0)
        self.attention_gate_min_ratio = getattr(training, "attention_gate_min_ratio", 3.0)
        self.last_attention_health = None
        self._best_is_healthy = False
        self._best_healthy_bleu1 = -float("inf")
        self._stall = 0

        if self.cfg.training.fine_tune:
            self.model.encoder.train()
        else:
            self.model.encoder.eval()

        param_groups = [
            {
                "params": self.model.decoder.parameters(),
                "lr": self.cfg.training.lr_decoder,
            }
        ]
        if self.cfg.training.fine_tune:
            encoder_params = [
                p for p in self.model.encoder.parameters() if p.requires_grad
            ]
            param_groups.append(
                {"params": encoder_params, "lr": self.cfg.training.lr_cnn}
            )
        self.optimizer = torch.optim.AdamW(param_groups)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="max", factor=0.5, patience=2
        )

        if self.cfg.training.fine_tune:
            trainable_enc = [p for p in self.model.encoder.parameters() if p.requires_grad]
            assert trainable_enc, "FINE-TUNE requested but encoder has no trainable params"
            assert len(self.optimizer.param_groups) == 2, (
                "FINE-TUNE requested but optimizer is not two-group"
            )
            enc_in_opt = any(
                p in set(self.optimizer.param_groups[1]["params"]) for p in trainable_enc
            )
            assert enc_in_opt, "FINE-TUNE requested but encoder params not in optimizer"
            self._log(
                "FINE-TUNE ACTIVE: %d encoder params trainable | encoder mode=%s"
                % (
                    len(trainable_enc),
                    "train" if self.model.encoder.training else "eval",
                )
            )

        self.best_bleu1 = -float("inf")
        self.start_epoch = 0
        self.batch_size = cfg.training.batch_size
        self.patience = getattr(cfg.training, "patience", 3)
        self.early_stopped = False

    def train_epoch(self):
        self.model.train()
        if self.cfg.training.fine_tune:
            self.model.encoder.train()
        else:
            self.model.encoder.eval()

        total_loss, n_batches = 0.0, 0
        t_start = time.time()
        for batch in self.train_loader:
            images = batch["images"].to(self.device)
            labels = batch["caption_ids"].to(self.device)

            logits, weights, _ = self.model(images, labels)
            ce = captioning_loss(logits, labels, pad_id=self.vocab.PAD)
            reg = doubly_stochastic_reg(
                weights,
                labels,
                pad_id=self.vocab.PAD,
                reduce=self.attention_reg_reduce,
            )
            loss = ce + self.attention_reg * reg
            if self.attention_entropy_weight:
                entropy_pen = attention_entropy_band(
                    weights,
                    labels,
                    pad_id=self.vocab.PAD,
                    low=self.attention_entropy_low,
                    high=self.attention_entropy_high,
                )
                loss = loss + self.attention_entropy_weight * entropy_pen

            self.optimizer.zero_grad()
            loss.backward()
            nn_utils.clip_grad_norm_(
                self.model.parameters(), self.cfg.training.grad_clip
            )
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1), time.time() - t_start

    def validate(self, max_samples=None):
        return validate_captions(
            self.model,
            self.val_loader,
            self.vocab,
            self.device,
            self.references_by_id,
            max_length=self.cfg.inference.max_length,
            max_samples=max_samples,
        )

    def _log(self, message, level="info"):
        if self.logger is None:
            print(message)
            return
        getattr(self.logger, level)(message)

    def train(self, epochs):
        epoch = self.start_epoch - 1
        for epoch in range(self.start_epoch, self.start_epoch + epochs):
            loss, seconds = self.train_epoch()

            line = f"epoch {epoch + 1}/{self.start_epoch + epochs}  loss {loss:.4f}  ({seconds:.0f}s)"
            improved = False
            healthy = False
            health = None
            if self.val_loader is not None:
                metrics, samples = self.validate()
                bleu1 = metrics[1]
                health = metrics.get("attention_health")
                self.last_attention_health = health
                healthy = is_healthy(
                    health,
                    max_entropy=self.attention_gate_max_entropy,
                    min_ratio=self.attention_gate_min_ratio,
                )
                improved = bleu1 > self.best_bleu1
                if improved:
                    self.best_bleu1 = bleu1
                line += (
                    f"  |  val BLEU-1 {bleu1:.4f}  BLEU-4 {metrics[4]:.4f}"
                    f"  {'(best)' if improved else ''}"
                )
                if health:
                    line += (
                        f"  |  attn H {health['entropy']:.3f}"
                        f"  ratio {health['ratio_median']:.2f}"
                        f"  sat {health['saturated'] * 100:.1f}%"
                        f"  beta {health['beta']:.2f}"
                        f"  {'healthy' if healthy else 'UNHEALTHY'}"
                    )
                self.scheduler.step(bleu1)
                if self.logger is not None and samples:
                    self.logger.info("  sample: %s", samples[0]["caption"])
            self._log(line)

            if self.checkpoints_dir is not None:
                self._save_last(epoch, health)
                if improved:
                    if self.attention_gate:
                        if healthy and bleu1 > self._best_healthy_bleu1:
                            self._save_best(epoch, bleu1, health)
                            self._best_healthy_bleu1 = bleu1
                            self._best_is_healthy = True
                        elif not self._best_is_healthy:
                            # Fallback so best.pt always exists; marked unhealthy.
                            self._save_best(epoch, bleu1, health)
                    else:
                        self._save_best(epoch, bleu1, health)

            if self.val_loader is not None and not improved:
                self._stall += 1
                if self.patience is not None and self._stall >= self.patience:
                    self.early_stopped = True
                    self._log(
                        f"early stopping: no val BLEU-1 improvement for "
                        f"{self._stall} epoch(s) (patience {self.patience})"
                    )
                    break
            else:
                self._stall = 0

        if self.attention_gate and not self._best_is_healthy:
            self._log(
                "attention gate never passed: best.pt holds the best-BLEU model "
                "and is marked unhealthy (see its metrics.attention)"
            )

        self.final_epoch = epoch
        return self.best_bleu1

    def _checkpoint_metrics(self, bleu1, health):
        metrics = {"best_bleu1": bleu1, "stage": self.stage}
        if health:
            metrics["attention"] = dict(health)
        return metrics

    def _save_last(self, epoch, health=None):
        path = checkpoint_paths(self.checkpoints_dir)[1]
        save_checkpoint(
            path,
            self.model,
            optimizer=self.optimizer,
            epoch=epoch,
            stage=self.stage,
            metrics=self._checkpoint_metrics(self.best_bleu1, health),
            model_config=self.model_config,
        )

    def _save_best(self, epoch, bleu1, health=None):
        path = checkpoint_paths(self.checkpoints_dir)[0]
        save_checkpoint(
            path,
            self.model,
            optimizer=self.optimizer,
            epoch=epoch,
            stage=self.stage,
            metrics=self._checkpoint_metrics(bleu1, health),
            model_config=self.model_config,
        )

    def resume(self, checkpoint_path):
        load_optimizer = not self.cfg.training.fine_tune
        info = load_checkpoint(
            checkpoint_path,
            self.model,
            optimizer=self.optimizer if load_optimizer else None,
            device=self.device,
        )
        self.start_epoch = info["epoch"] + 1
        self.best_bleu1 = info["metrics"].get("best_bleu1", -float("inf"))
        self._log(f"resumed from {checkpoint_path} at epoch {info['epoch']}")