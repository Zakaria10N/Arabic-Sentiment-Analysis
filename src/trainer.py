"""
Training loop for Arabic sentiment analysis model.
Improved version with Macro F1 and Early Stopping.
"""

import os
import json
import time
from typing import Dict, Optional

import torch
import numpy as np
from torch.optim import AdamW
from torch.amp import GradScaler, autocast
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, accuracy_score
from tqdm import tqdm

from .config import TrainingConfig


class SentimentTrainer:
    """Custom trainer for Arabic sentiment model."""

    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        config: TrainingConfig,
        device: Optional[str] = None,
        meta: Optional[Dict] = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        # Extra reproducibility metadata stored inside every checkpoint
        # (model name, max_length, preprocessing mode, seed, split hash, ...)
        self.meta: Dict = dict(meta or {})

        # Early Stopping settings
        self.patience = 2
        self.min_delta = 0.001
        self.epochs_without_improvement = 0

        # Device setup
        if device:
            self.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        print(f"Using device: {self.device}")
        self.model.to(self.device)

        # Optimizer
        no_decay = ["bias", "LayerNorm.weight"]

        optimizer_grouped_params = [
            {
                "params": [
                    p for n, p in model.named_parameters()
                    if not any(nd in n for nd in no_decay)
                ],
                "weight_decay": config.weight_decay,
            },
            {
                "params": [
                    p for n, p in model.named_parameters()
                    if any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.0,
            },
        ]

        self.optimizer = AdamW(
            optimizer_grouped_params,
            lr=config.learning_rate,
        )

        # Scheduler
        total_steps = len(train_loader) * config.num_epochs
        warmup_steps = int(total_steps * config.warmup_ratio)

        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

        # Mixed precision
        self.use_amp = config.fp16 and self.device.type == "cuda"
        self.scaler = GradScaler("cuda") if self.use_amp else None

        # Tracking
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "val_f1": [],
            "val_weighted_f1": [],
            "val_macro_f1": [],
            "val_accuracy": [],
        }

        self.best_f1 = 0.0
        self.best_epoch = 0

    def train_epoch(self, epoch: int) -> float:
        """Train for one epoch."""

        self.model.train()
        total_loss = 0
        num_batches = 0

        progress = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch+1}/{self.config.num_epochs}",
            leave=True,
        )

        for batch in progress:

            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)

            self.optimizer.zero_grad()

            if self.use_amp:
                with autocast("cuda"):
                    outputs = self.model(
                        input_ids, attention_mask, labels
                    )
                    loss = outputs["loss"]

                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.max_grad_norm,
                )

                self.scaler.step(self.optimizer)
                self.scaler.update()

            else:
                outputs = self.model(
                    input_ids, attention_mask, labels
                )
                loss = outputs["loss"]
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.max_grad_norm,
                )

                self.optimizer.step()

            self.scheduler.step()

            total_loss += loss.item()
            num_batches += 1

            progress.set_postfix({
                "loss": f"{loss.item():.4f}",
                "avg_loss": f"{total_loss / num_batches:.4f}",
                "lr": f"{self.scheduler.get_last_lr()[0]:.2e}",
            })

        return total_loss / num_batches

    @torch.no_grad()
    def evaluate(self) -> Dict:
        """Evaluate on validation set."""

        self.model.eval()

        total_loss = 0
        all_preds = []
        all_labels = []

        for batch in tqdm(
            self.val_loader,
            desc="Evaluating",
            leave=False,
        ):

            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)

            outputs = self.model(
                input_ids, attention_mask, labels
            )

            total_loss += outputs["loss"].item()

            preds = torch.argmax(
                outputs["logits"],
                dim=-1,
            )

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        avg_loss = total_loss / len(self.val_loader)

        weighted_f1 = f1_score(
            all_labels,
            all_preds,
            average="weighted",
            zero_division=0,
        )

        macro_f1 = f1_score(
            all_labels,
            all_preds,
            average="macro",
            zero_division=0,
        )

        accuracy = accuracy_score(
            all_labels,
            all_preds,
        )

        return {
            "loss": avg_loss,
            "f1": weighted_f1,
            "weighted_f1": weighted_f1,
            "macro_f1": macro_f1,
            "accuracy": accuracy,
        }

    def train(self) -> Dict:
        """Full training loop with Early Stopping."""

        print("\n" + "=" * 60)
        print(
            f"Starting training for {self.config.num_epochs} epochs"
        )
        print(f"Device: {self.device}")
        print(f"Train batches: {len(self.train_loader)}")
        print(f"Val batches: {len(self.val_loader)}")
        print("Model selection metric: Macro F1")
        print(f"Early Stopping patience: {self.patience}")
        print("=" * 60 + "\n")

        os.makedirs(self.config.output_dir, exist_ok=True)

        start_time = time.time()

        for epoch in range(self.config.num_epochs):

            train_loss = self.train_epoch(epoch)

            val_metrics = self.evaluate()

            print(f"\nEpoch {epoch + 1} Results:")
            print(f"  Train Loss:    {train_loss:.4f}")
            print(f"  Val Loss:      {val_metrics['loss']:.4f}")
            print(f"  Weighted F1:   {val_metrics['weighted_f1']:.4f}")
            print(f"  Macro F1:      {val_metrics['macro_f1']:.4f}")
            print(f"  Val Accuracy:  {val_metrics['accuracy']:.4f}")

            # Track history
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["val_f1"].append(val_metrics["weighted_f1"])
            self.history["val_weighted_f1"].append(
                val_metrics["weighted_f1"]
            )
            self.history["val_macro_f1"].append(
                val_metrics["macro_f1"]
            )
            self.history["val_accuracy"].append(
                val_metrics["accuracy"]
            )

            # Save best model based on Macro F1
            current_f1 = val_metrics["macro_f1"]

            if current_f1 > self.best_f1 + self.min_delta:

                self.best_f1 = current_f1
                self.best_epoch = epoch + 1
                self.epochs_without_improvement = 0

                save_path = os.path.join(
                    self.config.output_dir,
                    "best_model.pt",
                )

                torch.save({
                    # "epoch" is 1-based (human readable, matches printed logs).
                    # "epoch_index" keeps the raw 0-based loop index.
                    # Legacy checkpoints only have the 0-based value in "epoch";
                    # readers should prefer "epoch_index" when present.
                    "epoch": epoch + 1,
                    "epoch_index": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "f1": self.best_f1,
                    "macro_f1": self.best_f1,
                    "weighted_f1": val_metrics["weighted_f1"],
                    "val_accuracy": val_metrics["accuracy"],
                    "val_loss": val_metrics["loss"],
                    "config": {
                        "model_name": self.model.config.name_or_path,
                        "num_labels": self.model.num_labels,
                    },
                    "meta": self.meta,
                }, save_path)

                print(
                    f"  Saved best model! "
                    f"(epoch {epoch + 1}, "
                    f"Macro F1: {self.best_f1:.4f})"
                )

            else:

                self.epochs_without_improvement += 1

                print(
                    "  No significant improvement. "
                    f"Patience: {self.epochs_without_improvement}"
                    f"/{self.patience}"
                )

            # Early Stopping
            if self.epochs_without_improvement >= self.patience:

                print("\nEarly Stopping triggered!")
                print("Validation Macro F1 stopped improving.")
                break

        elapsed = time.time() - start_time

        print("\n" + "=" * 60)
        print(f"Training complete in {elapsed / 60:.1f} minutes")
        print(f"Best Macro F1: {self.best_f1:.4f}")
        print(f"Best Epoch: {self.best_epoch}")
        print("=" * 60 + "\n")

        # Save training history
        history_path = os.path.join(
            self.config.output_dir,
            "training_history.json",
        )

        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(
                self.history,
                f,
                indent=2,
            )

        print(f"Training history saved to {history_path}")

        return self.history