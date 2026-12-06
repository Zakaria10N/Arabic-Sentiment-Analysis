#!/usr/bin/env python3
"""
Evaluation script for Arabic Sentiment Analysis model.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --model_dir models/arabert-sentiment --output_dir results
"""
import sys
import os
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoTokenizer

from src.config import ModelConfig, DataConfig, TrainingConfig
from src.preprocessing import ArabicTextPreprocessor
from src.dataset import (
    load_combined_dataset,
    create_dataloaders,
    load_split_manifest,
)
from src.model import AraBERTSentimentClassifier
from src.evaluate import evaluate_model


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Arabic Sentiment Model")
    parser.add_argument("--model_dir", type=str, default="models/arabert-sentiment")
    parser.add_argument("--model_name", type=str, default="aubmindlab/bert-base-arabertv2")
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--batch_size", type=int, default=64)
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("Arabic Sentiment Analysis - Evaluation")
    print("=" * 60)

    # Device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    # Load model
    print("\n1. Loading model...")
    checkpoint_path = os.path.join(args.model_dir, "best_model.pt")
    if not os.path.exists(checkpoint_path):
        print(f"Error: Model not found at {checkpoint_path}")
        print("Run training first: python scripts/train.py")
        sys.exit(1)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {})
    meta = checkpoint.get("meta", {}) or {}

    # Prefer the model name recorded inside the checkpoint
    model_name = config.get("model_name") or args.model_name

    model = AraBERTSentimentClassifier(
        model_name=model_name,
        num_labels=config.get("num_labels", 3),
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    # Epoch display: prefer the 0-based "epoch_index" (new checkpoints),
    # otherwise treat the legacy "epoch" value as 0-based as well.
    if "epoch_index" in checkpoint:
        best_epoch = int(checkpoint["epoch_index"]) + 1
    elif "epoch" in checkpoint:
        best_epoch = int(checkpoint["epoch"]) + 1
    else:
        best_epoch = "?"
    print(f"  Loaded model from epoch {best_epoch} (1-based, "
          f"selected by validation F1)")
    stored_f1 = {
        k: checkpoint[k] for k in ("macro_f1", "weighted_f1", "f1")
        if k in checkpoint
    }
    print(f"  Checkpoint F1 values: {stored_f1}")
    if meta:
        print(f"  Base model: {meta.get('model_name', model_name)}")
        print(f"  max_length: {meta.get('max_length', '?')} | "
              f"dropout: {meta.get('dropout', '?')} | "
              f"seed: {meta.get('seed', '?')} | "
              f"preprocessing: {meta.get('preprocessing', '?')}")
        if meta.get("split_sha256"):
            print(f"  Training split SHA-256: {meta['split_sha256']}")

    # Load test data
    print("\n2. Loading test data...")
    manifest_path = os.path.join(args.model_dir, "split_manifest.json")
    if os.path.exists(manifest_path):
        data_splits, manifest = load_split_manifest(manifest_path)
        print(f"  Using saved split manifest: {manifest_path}")
        print(f"  Split sizes: {manifest.get('sizes', {})}")
        print(f"  Split SHA-256: {manifest.get('sha256', '?')}")
        if meta.get("split_sha256") and meta["split_sha256"] != manifest.get("sha256"):
            print("  WARNING: manifest hash differs from the hash stored in the "
                  "checkpoint - this is NOT the test set the model was trained on!")
    else:
        print(f"  WARNING: no split manifest at {manifest_path}; rebuilding the "
              "split deterministically. Results are only comparable if the code "
              "and source datasets are unchanged.")
        preprocessor = ArabicTextPreprocessor(model_name=model_name)
        data_config = DataConfig()
        data_splits = load_combined_dataset(data_config, preprocessor)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model_config = ModelConfig(model_name=model_name)
    training_config = TrainingConfig(batch_size=args.batch_size)

    loaders = create_dataloaders(data_splits, tokenizer, model_config, training_config)

    # Evaluate
    print("\n3. Evaluating on test set...")
    history_path = os.path.join(args.model_dir, "training_history.json")
    metrics = evaluate_model(
        model=model,
        dataloader=loaders["test"],
        device=device,
        output_dir=args.output_dir,
        history_path=history_path,
    )

    print(f"\n✅ Evaluation complete! Results saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
