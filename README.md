<h1 align="center">🌪️ NLP with Disaster Tweets</h1>
<p align="center"><b>From Classification to Transformer</b> · Từ mô hình phân loại cổ điển đến Transformer</p>

<p align="center">
  <img alt="Python"       src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-TF--IDF%20%2B%20LogReg-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="PyTorch"      src="https://img.shields.io/badge/PyTorch-DistilBERT-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="HuggingFace"  src="https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-DistilBERT-FFD21E">
  <img alt="Kaggle"       src="https://img.shields.io/badge/Kaggle-nlp--getting--started-20BEFF?logo=kaggle&logoColor=white">
  <img alt="License"      src="https://img.shields.io/badge/License-MIT-green">
</p>

<p align="center"><img src="assets/pipeline.svg" alt="Pipeline: Baseline TF-IDF → DistilBERT" width="820"></p>

---

## 🇻🇳 Giới thiệu

Dự án giải bài toán Kaggle **[Natural Language Processing with Disaster Tweets](https://www.kaggle.com/competitions/nlp-getting-started)**: cho một tweet, dự đoán tweet đó có nói về một **thảm hoạ thật** hay không (`target = 1` / `0`).

Repo trình bày **hành trình 2 bước** — một cách rất tự nhiên để học NLP:

1. **Baseline cổ điển** — TF-IDF + Logistic Regression: nhanh, nhẹ, dễ giải thích, dùng làm mốc so sánh.
2. **Transformer hiện đại** — fine-tune DistilBERT: hiểu ngữ cảnh hai chiều, thường cho kết quả tốt hơn.

## 🇬🇧 Overview

This project tackles the Kaggle **[Natural Language Processing with Disaster Tweets](https://www.kaggle.com/competitions/nlp-getting-started)** challenge: given a tweet, predict whether it refers to a **real disaster** (`target = 1` / `0`).

The repo walks through a **two-stage journey** — a natural way to learn practical NLP:

1. **Classic baseline** — TF-IDF + Logistic Regression: fast, lightweight, interpretable, a solid reference point.
2. **Modern transformer** — fine-tuned DistilBERT: bidirectional context understanding, typically stronger.

---

## 📊 Kết quả / Results

| # | Mô hình / Model | Đặc trưng / Features | Validation F1 |
|---|-----------------|----------------------|:-------------:|
| 01 | Logistic Regression | TF-IDF (1–2 gram, 10k) | **≈ 0.77** |
| 02 | DistilBERT (fine-tuned) | Contextual embeddings | **≈ 0.82 – 0.84** *(điển hình / typical)* |

> ℹ️ F1 của baseline lấy từ lần chạy gốc của notebook. Kết quả DistilBERT là mức điển hình cho tác vụ này — chạy lại notebook `02` (có GPU) để điền số thực tế của bạn.
> ℹ️ The baseline F1 comes from the original notebook run. The DistilBERT figure is typical for this task — re-run notebook `02` (with a GPU) to fill in your own number.

---

## 🗂️ Cấu trúc / Project structure

```
nlp-disaster-tweets/
├── notebooks/
│   ├── 01_baseline_tfidf_logreg.ipynb   # TF-IDF + Logistic Regression
│   └── 02_transformer_distilbert.ipynb  # Fine-tune DistilBERT
├── src/
│   ├── preprocess.py         # Hàm làm sạch text / text cleaning
│   ├── train_baseline.py     # Script baseline (CLI)
│   └── train_transformer.py  # Script DistilBERT (CLI)
├── assets/
│   └── pipeline.svg          # Sơ đồ pipeline / diagram
├── data/                     # Đặt train.csv, test.csv tại đây (không commit)
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 🚀 Bắt đầu / Getting started

**1. Cài đặt / Install**
```bash
git clone https://github.com/<your-username>/nlp-disaster-tweets.git
cd nlp-disaster-tweets
pip install -r requirements.txt
```

**2. Tải dữ liệu / Get the data** — từ [trang competition](https://www.kaggle.com/competitions/nlp-getting-started/data), đặt `train.csv` và `test.csv` vào thư mục `data/`:
```bash
kaggle competitions download -c nlp-getting-started -p data
unzip -o data/nlp-getting-started.zip -d data
```

**3. Chạy / Run**
```bash
# Baseline (nhanh, chỉ cần CPU)
python src/train_baseline.py --data-dir data --out submission_baseline.csv

# Transformer (khuyến nghị GPU)
python src/train_transformer.py --data-dir data --out submission_bert.csv --epochs 3
```

Hoặc mở trực tiếp các notebook trong `notebooks/` (chúng dùng đường dẫn Kaggle `/kaggle/input/...` để chạy ngay trên Kaggle).
Or open the notebooks in `notebooks/` directly (they use Kaggle's `/kaggle/input/...` paths to run as-is on Kaggle).

---

## 🧠 Điểm nhấn kỹ thuật / Technical highlights

- **Làm sạch text / Text cleaning** — chuẩn hoá URL, @mention, #hashtag, ký tự đặc biệt (`src/preprocess.py`).
- **TF-IDF n-gram** — kết hợp unigram + bigram để bắt cụm từ.
- **Stratified split** — giữ tỉ lệ lớp giữa train/validation.
- **Fine-tuning DistilBERT** — `AdamW`, linear scheduler với warmup 10%, gradient clipping, đánh giá bằng **F1** mỗi epoch.
- **F1-score** — thước đo chính của competition (phù hợp dữ liệu hơi mất cân bằng lớp).

---

## 📚 Nguồn / Credits

- Dữ liệu / Data: [Kaggle — Natural Language Processing with Disaster Tweets](https://www.kaggle.com/competitions/nlp-getting-started).
- Mô hình / Model: [DistilBERT](https://huggingface.co/distilbert-base-uncased) (Hugging Face Transformers).
- Notebooks gốc trên Kaggle: `dungle2007/notebook6ee346385e` (baseline) & `dungle2007/notebooke4264dd12d` (transformer).

<p align="center"><sub>Made with ☕ + PyTorch · MIT License</sub></p>
