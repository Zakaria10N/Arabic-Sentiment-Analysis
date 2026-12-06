"""
Dataset loading and preparation for Arabic sentiment analysis.
Supports multiple Arabic sentiment datasets from HuggingFace.
"""
import os
import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple

import torch
from torch.utils.data import Dataset
from datasets import load_dataset, concatenate_datasets
from transformers import AutoTokenizer
from sklearn.model_selection import train_test_split

from .config import DataConfig, ModelConfig, LABEL2ID
from .preprocessing import ArabicTextPreprocessor


class ArabicSentimentDataset(Dataset):
    """PyTorch Dataset for Arabic sentiment analysis."""

    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
        }


def load_ajgt_dataset() -> Tuple[list, list]:
    """Load Arabic Jordanian General Tweets dataset."""
    try:
        dataset = load_dataset(
            "komari6/ajgt_twitter_ar",
            "plain_text"
        )

        texts = dataset["train"]["text"]

        # 0 = negative, 1 = positive
        labels = [
            0 if int(label) == 0 else 2
            for label in dataset["train"]["label"]
        ]

        print("AJGT loaded successfully!")
        return texts, labels

    except Exception as e:
        print(f"Could not load AJGT dataset: {e}")
        return [], []


def load_ar_reviews() -> Tuple[list, list]:
    """
    Load Arabic book/hotel/product reviews dataset.
    Uses labr (Large-scale Arabic Book Reviews) from HuggingFace.
    """
    try:
        dataset = load_dataset("labr", trust_remote_code=True)
        texts = []
        labels = []
        for split in ["train", "test"]:
            if split in dataset:
                for item in dataset[split]:
                    text = item["text"]
                    rating = item["label"]
                    # Map 1-5 star ratings to sentiment
                    if rating <= 1:  # 1-2 stars
                        labels.append(0)  # negative
                        texts.append(text)
                    elif rating == 2:  # 3 stars
                        labels.append(1)  # neutral
                        texts.append(text)
                    else:  # 4-5 stars
                        labels.append(2)  # positive
                        texts.append(text)
        return texts, labels
    except Exception as e:
        print(f"Could not load LABR dataset: {e}")
        return [], []


def load_ar_sarcasm() -> Tuple[list, list]:
    """Load ArSarcasm sentiment dataset."""
    try:
        dataset = load_dataset("iabufarha/ar_sarcasm")

        texts = []
        labels = []

        for split in ["train", "test"]:
            if split in dataset:
                for item in dataset[split]:
                    text = item["tweet"]
                    sentiment = item["sentiment"]

                    label = int(sentiment)

                    if text and label in [0, 1, 2]:
                        texts.append(text)
                        labels.append(label)

        print("ArSarcasm loaded successfully!")
        return texts, labels

    except Exception as e:
        print(f"Could not load ArSarcasm dataset: {e}")
        return [], []

def load_combined_dataset(
    config: DataConfig,
    preprocessor: Optional[ArabicTextPreprocessor] = None,
) -> Dict[str, Tuple[list, list]]:
    """
    Load and combine multiple Arabic sentiment datasets.

    Returns:
        Dictionary with 'train', 'val', 'test' splits,
        each containing (texts, labels) tuple.
    """
    all_texts = []
    all_labels = []

    # Load ArSarcasm (primary - has 3-class sentiment)
    print("Loading ArSarcasm dataset...")
    texts, labels = load_ar_sarcasm()
    print(f"  ArSarcasm: {len(texts)} samples")
    all_texts.extend(texts)
    all_labels.extend(labels)

    # Load AJGT tweets
    print("Loading AJGT dataset...")
    texts, labels = load_ajgt_dataset()
    print(f"  AJGT: {len(texts)} samples")
    all_texts.extend(texts)
    all_labels.extend(labels)

    # Optionally limit samples
    if config.max_samples and len(all_texts) > config.max_samples:
        indices = np.random.RandomState(42).choice(
            len(all_texts), config.max_samples, replace=False
        )
        all_texts = [all_texts[i] for i in indices]
        all_labels = [all_labels[i] for i in indices]

# Preprocess
    if preprocessor:
        print("Preprocessing texts...")
        all_texts = preprocessor.preprocess_batch(all_texts)

    # Filter empty texts
    valid = [(t, l) for t, l in zip(all_texts, all_labels) if t.strip()]
    all_texts = [t for t, _ in valid]
    all_labels = [l for _, l in valid]

    print(f"\nTotal samples: {len(all_texts)}")

    if len(all_labels) == 0:
        raise ValueError(
            "No samples loaded! Check Hugging Face dataset loading."
        )

    for label_name, label_id in LABEL2ID.items():
        count = sum(1 for l in all_labels if l == label_id)
        print(f"  {label_name}: {count} ({count/len(all_labels)*100:.1f}%)")

    # Split: train / val / test
    train_texts, temp_texts, train_labels, temp_labels = train_test_split(
        all_texts, all_labels,
        test_size=config.test_size + config.val_size,
        random_state=42,
        stratify=all_labels,
    )

    relative_val = config.val_size / (config.test_size + config.val_size)

    val_texts, test_texts, val_labels, test_labels = train_test_split(
        temp_texts, temp_labels,
        test_size=1 - relative_val,
        random_state=42,
        stratify=temp_labels,
    )

    print("\nSplit sizes:")
    print(f"  Train: {len(train_texts)}")
    print(f"  Val:   {len(val_texts)}")
    print(f"  Test:  {len(test_texts)}")

    return {
        "train": (train_texts, train_labels),
        "val": (val_texts, val_labels),
        "test": (test_texts, test_labels),
    }


def save_split_manifest(data_splits: Dict, path: str) -> str:
    """
    Persist the exact train/val/test split to disk (Phase-0 integrity fix).

    Evaluation reloads this manifest instead of re-deriving the split, so the
    test set can never silently change between runs (code edits, dataset
    updates, preprocessing changes, ...).

    Returns:
        SHA-256 hex digest over (split, label, text) of every sample.
    """
    import datetime
    import hashlib
    import json

    payload = {
        "version": 1,
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "sizes": {},
        "class_distribution": {},
        "splits": {},
    }
    digest = hashlib.sha256()

    for split_name, (texts, labels) in data_splits.items():
        texts = [str(t) for t in texts]
        labels = [int(l) for l in labels]

        payload["splits"][split_name] = {"texts": texts, "labels": labels}
        payload["sizes"][split_name] = len(texts)

        dist: Dict[str, int] = {}
        for label in labels:
            key = str(label)
            dist[key] = dist.get(key, 0) + 1
        payload["class_distribution"][split_name] = dist

        for text, label in zip(texts, labels):
            digest.update(f"{split_name}\t{label}\t{text}\n".encode("utf-8"))

    payload["sha256"] = digest.hexdigest()

    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)

    return payload["sha256"]


def load_split_manifest(path: str):
    """
    Load a split manifest written by save_split_manifest().

    Returns:
        (data_splits, payload) where data_splits maps
        split_name -> (texts, labels).
    """
    import json

    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    data_splits = {
        name: (block["texts"], block["labels"])
        for name, block in payload.get("splits", {}).items()
    }
    return data_splits, payload


def create_dataloaders(
    data_splits: Dict,
    tokenizer,
    model_config: ModelConfig,
    training_config,
) -> Dict[str, torch.utils.data.DataLoader]:
    """Create PyTorch DataLoaders for each split."""
    loaders = {}

    for split_name, (texts, labels) in data_splits.items():
        dataset = ArabicSentimentDataset(
            texts=texts,
            labels=labels,
            tokenizer=tokenizer,
            max_length=model_config.max_length,
        )

        shuffle = split_name == "train"
        batch_size = training_config.batch_size

        loaders[split_name] = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=True,
        )

    return loaders
