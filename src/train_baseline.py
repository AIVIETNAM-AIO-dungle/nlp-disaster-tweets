"""Baseline: TF-IDF + Logistic Regression.

Chạy / Run:
    python src/train_baseline.py --data-dir data --out submission_baseline.csv

Thư mục data cần có train.csv và test.csv (tải từ Kaggle competition
"nlp-getting-started"). The data dir must contain train.csv and test.csv.
"""
import argparse
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report

from preprocess import clean


def main(data_dir: str, out: str) -> None:
    train = pd.read_csv(f"{data_dir}/train.csv")
    test = pd.read_csv(f"{data_dir}/test.csv")

    train["clean_text"] = train["text"].apply(clean)
    test["clean_text"] = test["text"].apply(clean)

    X_tr, X_v, y_tr, y_val = train_test_split(
        train["clean_text"], train["target"],
        test_size=0.2, random_state=42, stratify=train["target"],
    )

    vec = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), stop_words="english")
    X_tr_t = vec.fit_transform(X_tr)
    X_v_t = vec.transform(X_v)

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_tr_t, y_tr)

    val_pred = clf.predict(X_v_t)
    print(f"Validation F1: {f1_score(y_val, val_pred):.4f}")
    print(classification_report(y_val, val_pred))

    # Retrain on full data, predict test
    vec_final = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), stop_words="english")
    X_full = vec_final.fit_transform(train["clean_text"])
    clf.fit(X_full, train["target"])
    test_pred = clf.predict(vec_final.transform(test["clean_text"]))

    pd.DataFrame({"id": test["id"], "target": test_pred}).to_csv(out, index=False)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="submission_baseline.csv")
    args = p.parse_args()
    main(args.data_dir, args.out)
