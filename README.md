<<<<<<< HEAD
<div align="center">

# 🇸🇦 Arabic Sentiment Analysis

![CI](https://github.com/salehA13/arabic-sentiment-analysis/actions/workflows/ci.yml/badge.svg)

**Deep learning pipeline for Arabic text sentiment classification using fine-tuned AraBERT**

[![Python 3.9+](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/🤗_Transformers-4.35+-FFD21E?style=for-the-badge)](https://huggingface.co/docs/transformers)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)
[![Code style: black](https://img.shields.io/badge/Code_Style-Black-000000?style=for-the-badge)](https://github.com/psf/black)

[Features](#-key-features) · [Architecture](#-architecture) · [Results](#-results) · [Quick Start](#-quick-start) · [Demo](#-interactive-demo)

</div>

---

## 💡 Why This Project?

Arabic is the 5th most spoken language globally (~400M+ speakers), yet it remains **severely underrepresented** in NLP research and tooling. Most sentiment analysis solutions are English-first, leaving Arabic-speaking markets — e-commerce, social media, customer support — without reliable automated sentiment understanding.

This project builds a **production-ready Arabic sentiment analysis pipeline** that handles the unique challenges of Arabic NLP:

- **Morphological complexity** — Arabic words carry extensive inflectional information
- **Dialectal variation** — Modern Standard Arabic vs. regional dialects (Gulf, Levantine, Egyptian)
- **Diacritics & orthographic variation** — Multiple valid spellings for the same word
- **Right-to-left script** — Requires specialized tokenization and preprocessing

By fine-tuning [AraBERT v2](https://arxiv.org/abs/2003.00104) — a BERT model pre-trained on 77GB of Arabic text — this pipeline achieves strong 3-class sentiment classification (positive / neutral / negative) on real-world Arabic social media data.

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| 🏗️ **Custom Training Loop** | Full control over learning rate scheduling, gradient clipping, and mixed-precision training |
| 🔤 **Arabic Preprocessing** | URL/mention removal, diacritics stripping, character-run reduction, with optional AraBERT (Farasa) preparation when available |
| 📊 **Multi-Dataset Support** | Combines ArSarcasm (10,547) + AJGT (1,800) = 12,347 samples for robust training |
| 📈 **Comprehensive Evaluation** | Per-class metrics, confusion matrix, training curves, classification reports |
| 🚀 **Production Inference** | Single text, batch prediction, and interactive CLI mode |
| 🎨 **Streamlit Demo** | Interactive web UI with real-time probability visualization |
| 🔁 **Reproducible** | Seeded random states, pinned dependencies, split manifest with SHA-256, per-run `run_config.json` |

---

## 🏛️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Raw Arabic Text                       │
│            "هذا المنتج ممتاز والجودة عالية"               │
└───────────────────────┬─────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────┐
│              Arabic Preprocessing Layer                  │
│  ┌─────────────┐ ┌──────────────┐ ┌──────────────────┐  │
│  │  Diacritics │ │  URL Cleaning │ │  AraBERT Prep    │  │
│  │   Removal   │ │  & Mentions  │ │ (when available) │  │
│  └─────────────┘ └──────────────┘ └──────────────────┘  │
└───────────────────────┬─────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────┐
│            AraBERT v2 Tokenizer (WordPiece)              │
│                   max_length = 128                        │
└───────────────────────┬─────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────┐
│              AraBERT v2 Transformer Encoder               │
│         12 layers · 768 hidden · 12 heads · 136M params  │
└───────────────────────┬─────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────┐
│         Classification Head: [CLS] → Dropout → Linear    │
│                      768 → 3 classes                      │
│          (Optional: 2-layer MLP with GELU activation)     │
└───────────────────────┬─────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────┐
│           😞 Negative  │  😐 Neutral  │  😊 Positive      │
└─────────────────────────────────────────────────────────┘
```

---

## 📊 Results

### Overall Metrics

**Test set (1,853 samples, 15% held-out, never used for tuning):**

| Metric | Score |
|--------|------:|
| **Accuracy** | **74.74%** |
| **F1 (weighted)** | 74.76% |
| **F1 (macro)** | 74.52% |
| Precision (weighted) | 74.98% |
| Recall (weighted) | 74.74% |

**Best validation epoch (Epoch 3 of 5, used for model selection):**

| Metric | Score |
|--------|------:|
| Validation Accuracy | 78.13% |
| Validation F1 (weighted) | 78.17% |
| Validation F1 (macro) | 77.48% |

> The 3.4-point val→test gap is expected: the best epoch is *selected* on the
> validation set (selection bias), and the corpus contains duplicated tweets
> (see `results/metrics.json`).

### Per-Class Performance (test set)

| Class | Precision | Recall | F1-Score | Support |
|-------|----------:|-------:|---------:|--------:|
| 😞 Negative | 0.730 | 0.776 | 0.752 | 665 |
| 😐 Neutral | 0.786 | 0.719 | 0.751 | 801 |
| 😊 Positive | 0.709 | 0.757 | 0.733 | 387 |

> Exact metrics: `results/metrics.json` (identical copy: `results-v2/metrics.json`).
> Confusion matrix: `results/confusion_matrix.png`.
> Reproduce with `python scripts/evaluate.py --model_dir models/arabert-sentiment-v2 --output_dir results-v2`.

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Base Model | `aubmindlab/bert-base-arabertv2` |
| Optimizer | AdamW (weight decay: 0.01) |
| Learning Rate | 2e-5 with linear warmup (10%) + decay |
| Batch Size | 32 |
| Epochs | 5 (Early Stopping patience: 2, monitored: val Macro F1) |
| Best Epoch | 3 |
| Mixed Precision | FP16 (CUDA only; training here ran on CPU) |
| Gradient Clipping | max norm 1.0 |
| Random Seed | 42 (Python / NumPy / PyTorch) |
| Preprocessing | Basic Arabic path (`basic_v1`) — Farasa unavailable in this environment |

Each run writes `run_config.json`, `split_manifest.json` (exact split +
SHA-256) and `training_history.json` next to `best_model.pt`, so any result
can be traced back to its data split and hyperparameters.

---

## 📁 Project Structure

```
arabic-sentiment-analysis/
├── src/                        # Core library
│   ├── __init__.py             # Package exports
│   ├── config.py               # Configuration dataclasses
│   ├── preprocessing.py        # Arabic text preprocessing
│   ├── dataset.py              # Dataset loading & DataLoaders
│   ├── model.py                # AraBERT classifier architecture
│   ├── trainer.py              # Custom training loop
│   ├── evaluate.py             # Evaluation & visualization
│   └── inference.py            # Prediction & interactive mode
├── scripts/                    # Entry points
│   ├── train.py                # Training script
│   ├── evaluate.py             # Evaluation script
│   └── predict.py              # Prediction script
├── app/
│   └── streamlit_app.py        # Interactive demo app
├── tests/                      # Unit & integration tests
│   ├── __init__.py
│   ├── test_preprocessing.py
│   ├── test_model.py
│   └── test_config.py
├── models/                     # Saved checkpoints (.gitignored)
├── data/                       # Dataset cache (.gitignored)
├── results/                    # Evaluation outputs
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- pip
- (Optional) CUDA-compatible GPU for training

### 1. Clone & Install

```bash
git clone https://github.com/salehA13/arabic-sentiment-analysis.git
cd arabic-sentiment-analysis

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Train the Model

```bash
# Default configuration (5 epochs, batch_size=32, lr=2e-5)
python scripts/train.py

# Custom hyperparameters
python scripts/train.py --epochs 10 --batch_size 16 --lr 3e-5

# With MLP classification head
python scripts/train.py --use_mlp_head
```

> Datasets are downloaded automatically from HuggingFace Hub on first run.

### 3. Evaluate

```bash
python scripts/evaluate.py
```

Outputs:
- `results/metrics.json` — Full metrics report
- `results/confusion_matrix.png` — Confusion matrix heatmap
- `results/training_curves.png` — Loss & metric curves

### 4. Predict

```bash
# Interactive mode
python scripts/predict.py

# Single text
python scripts/predict.py --text "هذا المنتج ممتاز والجودة عالية"

# Batch from file
python scripts/predict.py --input_file texts.txt --output_file predictions.json
```

### 5. Run Tests

```bash
python -m pytest tests/ -v
```

---

## 🎨 Interactive Demo

Launch the Streamlit web app for real-time sentiment analysis:

```bash
streamlit run app/streamlit_app.py
```

<!-- TODO: Add screenshot -->
<!-- ![Demo Screenshot](assets/demo_screenshot.png) -->

The demo features:
- RTL Arabic text input
- Real-time sentiment prediction
- Interactive probability bar chart
- Example texts for quick testing

---

## 📚 Dataset

This model trains on a combination of two public Arabic sentiment datasets:

| Dataset | Source | Samples | Labels | Description |
|---------|--------|--------:|--------|-------------|
| [ArSarcasm](https://huggingface.co/datasets/ar_sarcasm) | HuggingFace | 10,547 | 3-class | Arabic tweets with sentiment & sarcasm annotations |
| [AJGT](https://huggingface.co/datasets/ajgt_twitter_ar) | HuggingFace | 1,800 | Binary → 3-class | Arabic Jordanian General Tweets |

**Total: 12,347 samples** (after filtering) with a stratified 70/15/15
train/validation/test split → **8,642 / 1,852 / 1,853**.

Class distribution: Neutral 43.2% (5,340) · Negative 35.9% (4,429) ·
Positive 20.9% (2,578).

> **Data-quality note:** the raw corpus contains 419 duplicated rows
> (121 of them with conflicting labels) and a small number of texts shared
> across splits. Deduplication is planned as the next step (Phase 1); the
> current numbers above are the un-deduplicated baseline.

---

## 🔧 Technical Details

<details>
<summary><b>Arabic Preprocessing Pipeline (`basic_v1`)</b></summary>

The shipped model was trained with the **basic** path (the optional
AraBERT/Farasa preparation requires Java + Farasa, which are not installed in
this environment). The pipeline applied at both training and inference is:

1. **URL & mention removal** — strip `http(s)://…`, `@user`, and `#` symbols
2. **Diacritics stripping** — remove tashkeel (حركات)
3. **Repeated character reduction** — collapse runs of 3+ identical chars to 2
4. **Whitespace normalization**
5. **(Optional) AraBERT-specific preparation** — Farasa segmentation, applied
   automatically only when `arabert` + Java are available; the active mode is
   recorded in each checkpoint (`meta.preprocessing`) and a warning is printed
   if train and serve modes differ

> Character-level normalization helpers (`normalize_arabic`) exist in
> `src/preprocessing.py` but are **not** part of the active pipeline in v1.

</details>

<details>
<summary><b>Model Architecture</b></summary>

- **Encoder:** AraBERT v2 (`aubmindlab/bert-base-arabertv2`) — BERT-base architecture pre-trained on 77GB of Arabic text
- **Classification Head:** `[CLS] → Dropout(0.1) → Linear(768, 3)` or optionally a 2-layer MLP with GELU activation
- **Loss:** Cross-entropy
- **Total parameters:** ~136M

</details>

<details>
<summary><b>Training Strategy</b></summary>

- **Optimizer:** AdamW with differential weight decay (no decay on bias & LayerNorm)
- **Schedule:** Linear warmup (10% of steps) → linear decay
- **Mixed precision:** FP16 on CUDA via `torch.amp`
- **Gradient clipping:** Max norm 1.0
- **Reproducibility:** Seeded RNG for Python, NumPy, and PyTorch

</details>

---

## 📖 References

- Antoun, W., Baly, F., & Hajj, H. (2020). [AraBERT: Transformer-based Model for Arabic Language Understanding](https://arxiv.org/abs/2003.00104). *OSACT Workshop, LREC 2020*.
- Abu Farha, I., & Magdy, W. (2020). [From Arabic Sentiment Analysis to Sarcasm Detection](https://aclanthology.org/2020.osact-1.5/). *OSACT Workshop, LREC 2020*.
- Wolf, T., et al. (2020). [HuggingFace Transformers: State-of-the-Art NLP](https://github.com/huggingface/transformers).

---

<div align="center">

### Built by [Saleh Almansour](https://github.com/salehA13)

*If you found this useful, consider giving it a ⭐*

</div>
=======
مشروع تحليل المشاعر للنصوص العربية باستخدام AraBERT

1. مقدمة المشروع

يهدف هذا المشروع إلى بناء نظام ذكي لمعالجة اللغة العربية الطبيعية (NLP)، يقوم بتحليل النصوص العربية وتصنيف المشاعر الموجودة فيها باستخدام تقنيات التعلم العميق ونموذج AraBERT.

2. فكرة المشروع

يقوم النظام باستقبال نص باللغة العربية، ثم تحليله وتحديد نوع المشاعر التي يعبر عنها، وتصنيفه إلى واحدة من ثلاث فئات:

- إيجابي (Positive)
- سلبي (Negative)
- محايد (Neutral)

3. أهداف المشروع

- تطبيق تقنيات معالجة اللغة الطبيعية (NLP).
- تحليل وفهم النصوص العربية.
- استخدام نماذج التعلم العميق.
- بناء نموذج لتصنيف المشاعر.
- تقييم أداء النموذج وتحليل النتائج.

4. النموذج المستخدم

تم استخدام نموذج AraBERT، وهو نموذج لغوي مبني على تقنية BERT ومخصص للغة العربية.

النموذج المستخدم:
"aubmindlab/bert-base-arabertv2"

ويعتمد على تقنية المحولات (Transformers) لفهم سياق الكلمات والعلاقات بينها داخل النص.

5. مجموعات البيانات

تم استخدام مجموعتي بيانات:

- ArSarcasm Dataset
- AJGT Dataset

ويبلغ إجمالي البيانات المستخدمة 12,347 عينة.

6. التقنيات والمكتبات المستخدمة

- Python
- PyTorch
- Transformers
- Hugging Face
- NumPy
- Scikit-learn
- Pandas
- Matplotlib

7. مراحل عمل المشروع

1. تحميل البيانات وتجهيزها.
2. تنظيف النصوص العربية ومعالجتها.
3. تقسيم البيانات إلى مجموعات التدريب والتحقق والتقييم.
4. تحويل النصوص إلى تمثيلات رقمية باستخدام Tokenizer.
5. تدريب نموذج AraBERT.
6. تقييم النموذج باستخدام مقاييس الأداء.
7. تصنيف النصوص الجديدة.

8. نتائج التقييم

وفقًا لنتائج التقييم المسجلة للمشروع:

- Accuracy: 74.74%
- Weighted F1-Score: 74.76%
- Macro F1-Score: 74.52%

9. هيكل المشروع

arabic-sentiment-analysis/
│
├── app/
├── data/
├── models/
├── results/
├── results-v2/
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── src/
├── tests/
└── README.md

10. طريقة تشغيل المشروع

تثبيت المكتبات

pip install -r requirements.txt

تدريب النموذج

python scripts/train.py --epochs 5 --batch_size 32 --lr 2e-5

تقييم النموذج

python scripts/evaluate.py

11. الخلاصة

يمثل هذا المشروع تطبيقًا عمليًا لتقنيات معالجة اللغة العربية الطبيعية والتعلم العميق، من خلال استخدام AraBERT في تحليل المشاعر وتصنيف النصوص العربية إلى إيجابية وسلبية ومحايدة.

مجال المشروع: معالجة اللغة الطبيعية (NLP) والتعلم العميق (Deep Learning).

لغة البرمجة: Python.
>>>>>>> 9ee7344e4bc8a6f63dc3d08483a4cd11893d584c
