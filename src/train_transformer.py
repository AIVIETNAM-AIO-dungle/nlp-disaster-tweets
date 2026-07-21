"""Transformer: fine-tune DistilBERT for disaster-tweet classification.

Chạy / Run (khuyến nghị có GPU / GPU recommended):
    python src/train_transformer.py --data-dir data --out submission_bert.csv --epochs 3

Thư mục data cần có train.csv và test.csv. The data dir needs train.csv and test.csv.
"""
import argparse
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    get_linear_schedule_with_warmup,
)

MODEL_NAME = "distilbert-base-uncased"


class TweetDataset(Dataset):
    def __init__(self, encodings, labels=None):
        self.encodings = encodings
        self.labels = labels.reset_index(drop=True) if labels is not None else None

    def __len__(self):
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx])
        return item


def train_epoch(model, loader, optimizer, scheduler, device):
    model.train()
    total_loss = 0.0
    for batch in loader:
        optimizer.zero_grad()
        out = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            labels=batch["labels"].to(device),
        )
        out.loss.backward()
        total_loss += out.loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
    return total_loss / len(loader)


@torch.no_grad()
def predict(model, loader, device, with_labels=False):
    model.eval()
    preds, labels = [], []
    for batch in loader:
        out = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        )
        preds.extend(torch.argmax(out.logits, dim=1).cpu().numpy())
        if with_labels:
            labels.extend(batch["labels"].numpy())
    return (preds, labels) if with_labels else preds


def main(data_dir, out, epochs, max_len, batch_size):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_NAME)
    train = pd.read_csv(f"{data_dir}/train.csv")
    test = pd.read_csv(f"{data_dir}/test.csv")

    X_tr, X_val, y_tr, y_val = train_test_split(
        train["text"], train["target"],
        test_size=0.2, random_state=42, stratify=train["target"],
    )

    def enc(texts):
        return tokenizer(texts.tolist(), padding="max_length", truncation=True,
                         max_length=max_len, return_tensors="pt")

    train_loader = DataLoader(TweetDataset(enc(X_tr), y_tr), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TweetDataset(enc(X_val), y_val), batch_size=batch_size)

    model = DistilBertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(device)
    optimizer = AdamW(model.parameters(), lr=2e-5)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    for e in range(epochs):
        loss = train_epoch(model, train_loader, optimizer, scheduler, device)
        vp, vl = predict(model, val_loader, device, with_labels=True)
        print(f"Epoch {e+1}/{epochs} - loss {loss:.4f} - val F1 {f1_score(vl, vp):.4f}")

    test_loader = DataLoader(TweetDataset(enc(test["text"])), batch_size=batch_size)
    test_pred = predict(model, test_loader, device)
    pd.DataFrame({"id": test["id"], "target": test_pred}).to_csv(out, index=False)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="submission_bert.csv")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-len", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=16)
    a = p.parse_args()
    main(a.data_dir, a.out, a.epochs, a.max_len, a.batch_size)
