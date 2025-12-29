import argparse
import random
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch import nn

from .data_utils import load_samples, tokenize


class BowClassifier(nn.Module):
    """Bag-of-words baseline."""

    def __init__(self, vocab_size: int, embed_dim: int, num_classes: int):
        super().__init__()
        self.embedding = nn.EmbeddingBag(vocab_size, embed_dim, mode="mean")
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, text: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        x = self.embedding(text, offsets)
        return self.head(x)


class AttentionClassifier(nn.Module):
    """Lightweight self-attention encoder with attention pooling."""

    def __init__(self, vocab_size: int, embed_dim: int, num_classes: int, max_seq_len: int = 128, nhead: int = 4):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_embedding = nn.Embedding(max_seq_len, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.attn_proj = nn.Linear(embed_dim, 1)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, tokens: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        # tokens: (B, L), padding_mask: (B, L) with True at PAD
        bsz, seqlen = tokens.shape
        pos_ids = torch.arange(seqlen, device=tokens.device).unsqueeze(0).expand(bsz, seqlen)
        x = self.embedding(tokens) + self.pos_embedding(pos_ids)
        x = self.encoder(x, src_key_padding_mask=padding_mask)
        scores = self.attn_proj(torch.tanh(x)).squeeze(-1)  # (B, L)
        scores = scores.masked_fill(padding_mask, float("-inf"))
        attn = torch.softmax(scores, dim=1).unsqueeze(-1)  # (B, L, 1)
        pooled = (attn * x).sum(dim=1)
        return self.head(pooled)


def build_vocab(samples: List[Dict[str, str]], vocab_size: int) -> Tuple[List[str], Dict[str, int]]:
    counter: Dict[str, int] = {}
    for sample in samples:
        for tok in tokenize(sample["text"]):
            counter[tok] = counter.get(tok, 0) + 1
    sorted_tokens = sorted(counter.items(), key=lambda kv: kv[1], reverse=True)
    vocab = ["<pad>", "<unk>"] + [tok for tok, _ in sorted_tokens[: max(0, vocab_size - 2)]]
    stoi = {tok: idx for idx, tok in enumerate(vocab)}
    return vocab, stoi


def encode_sample(text: str, stoi: Dict[str, int]) -> List[int]:
    tokens = tokenize(text)
    if not tokens:
        return [stoi.get("<unk>", 1)]
    return [stoi.get(tok, stoi.get("<unk>", 1)) for tok in tokens]


def batchify(batch: List[Dict[str, str]], stoi: Dict[str, int], label_to_idx: Dict[str, int]):
    offsets = [0]
    indices: List[int] = []
    targets: List[int] = []
    for sample in batch:
        token_ids = encode_sample(sample["text"], stoi)
        indices.extend(token_ids)
        offsets.append(offsets[-1] + len(token_ids))
        targets.append(label_to_idx[sample["label"]])
    offsets = offsets[:-1]
    text_tensor = torch.tensor(indices, dtype=torch.long)
    offset_tensor = torch.tensor(offsets, dtype=torch.long)
    target_tensor = torch.tensor(targets, dtype=torch.long)
    return text_tensor, offset_tensor, target_tensor


def batchify_with_padding(
    batch: List[Dict[str, str]], stoi: Dict[str, int], label_to_idx: Dict[str, int], max_seq_len: int
):
    token_lists: List[List[int]] = []
    targets: List[int] = []
    max_len_in_batch = 1
    for sample in batch:
        ids = encode_sample(sample["text"], stoi)[:max_seq_len]
        token_lists.append(ids)
        targets.append(label_to_idx[sample["label"]])
        max_len_in_batch = max(max_len_in_batch, len(ids))

    seq_len = min(max_len_in_batch, max_seq_len)
    text_tensor = torch.zeros((len(batch), seq_len), dtype=torch.long)
    padding_mask = torch.ones((len(batch), seq_len), dtype=torch.bool)
    for i, ids in enumerate(token_lists):
        trunc = ids[:seq_len]
        text_tensor[i, : len(trunc)] = torch.tensor(trunc, dtype=torch.long)
        padding_mask[i, : len(trunc)] = False
    target_tensor = torch.tensor(targets, dtype=torch.long)
    return text_tensor, padding_mask, target_tensor


def accuracy(model: nn.Module, data: List[Dict[str, str]], stoi, label_to_idx, device, max_seq_len: int) -> float:
    if not data:
        return 0.0
    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(data), 64):
            batch = data[i : i + 64]
            if isinstance(model, AttentionClassifier):
                text, padding_mask, targets = batchify_with_padding(batch, stoi, label_to_idx, max_seq_len=max_seq_len)
                logits = model(text.to(device), padding_mask.to(device))
            else:
                text, offsets, targets = batchify(batch, stoi, label_to_idx)
                logits = model(text.to(device), offsets.to(device))
            preds = logits.argmax(dim=1).cpu()
            correct += (preds == targets).sum().item()
    return correct / len(data)


def train_classifier(
    train_path: str,
    val_path: str | None,
    save_path: str,
    vocab_size: int,
    embed_dim: int,
    epochs: int,
    batch_size: int,
    max_train: int | None = None,
    max_val: int | None = None,
    model_type: str = "bow",
    max_seq_len: int = 128,
):
    train_samples = load_samples(train_path, max_items=max_train)
    val_samples = load_samples(val_path, max_items=max_val) if val_path else []

    labels = sorted({s["label"] for s in train_samples})
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    idx_to_label = {i: lbl for lbl, i in label_to_idx.items()}

    vocab, stoi = build_vocab(train_samples, vocab_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model_type == "attention":
        model = AttentionClassifier(len(vocab), embed_dim, len(labels), max_seq_len=max_seq_len).to(device)
    else:
        model = BowClassifier(len(vocab), embed_dim, len(labels)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)

    for epoch in range(epochs):
        model.train()
        random.shuffle(train_samples)
        total_loss = 0.0
        for i in range(0, len(train_samples), batch_size):
            batch = train_samples[i : i + batch_size]
            if isinstance(model, AttentionClassifier):
                text, padding_mask, targets = batchify_with_padding(batch, stoi, label_to_idx, max_seq_len=max_seq_len)
                logits = model(text.to(device), padding_mask.to(device))
            else:
                text, offsets, targets = batchify(batch, stoi, label_to_idx)
                logits = model(text.to(device), offsets.to(device))
            optimizer.zero_grad()
            loss = criterion(logits, targets.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        train_acc = accuracy(model, train_samples, stoi, label_to_idx, device, max_seq_len)
        val_acc = accuracy(model, val_samples, stoi, label_to_idx, device, max_seq_len) if val_samples else 0.0
        print(
            f"Epoch {epoch+1}/{epochs} "
            f"loss={total_loss/ max(1, len(train_samples)//batch_size):.4f} "
            f"train_acc={train_acc:.3f} "
            f"val_acc={val_acc:.3f}"
        )

    payload = {
        "model_state": model.state_dict(),
        "vocab": vocab,
        "label_to_idx": label_to_idx,
        "idx_to_label": idx_to_label,
        "embed_dim": embed_dim,
        "model_type": model_type,
        "max_seq_len": max_seq_len,
    }
    torch.save(payload, save_path)
    print(f"Saved classifier to {save_path}")


def load_classifier(model_path: str):
    checkpoint = torch.load(model_path, map_location="cpu")
    vocab = checkpoint["vocab"]
    label_to_idx = checkpoint["label_to_idx"]
    model_type = checkpoint.get("model_type", "bow")
    max_seq_len = checkpoint.get("max_seq_len", 128)
    if model_type == "attention":
        model = AttentionClassifier(len(vocab), checkpoint["embed_dim"], len(label_to_idx), max_seq_len=max_seq_len)
    else:
        model = BowClassifier(len(vocab), checkpoint["embed_dim"], len(label_to_idx))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, vocab, label_to_idx, model_type, max_seq_len


def predict_question(model: nn.Module, vocab: List[str], label_to_idx: Dict[str, int], text: str) -> str:
    stoi = {tok: idx for idx, tok in enumerate(vocab)}
    idx_to_label = {v: k for k, v in label_to_idx.items()}

    if isinstance(model, AttentionClassifier):
        token_ids = encode_sample(text, stoi)[: model.max_seq_len]
        seq_len = max(1, len(token_ids))
        tokens = torch.zeros((1, seq_len), dtype=torch.long)
        padding = torch.ones((1, seq_len), dtype=torch.bool)
        tokens[0, :seq_len] = torch.tensor(token_ids, dtype=torch.long)
        padding[0, :seq_len] = False
        logits = model(tokens, padding)
    else:
        token_ids = encode_sample(text, stoi)
        offsets = torch.tensor([0], dtype=torch.long)
        logits = model(torch.tensor(token_ids, dtype=torch.long), offsets)
    pred = logits.argmax(dim=1).item()
    return idx_to_label[pred]


def main():
    parser = argparse.ArgumentParser(description="Train a lightweight question classifier.")
    parser.add_argument(
        "--train_json",
        default="DLCV_Final1/train_sample/train_sample.json",
        help="Training annotations path.",
    )
    parser.add_argument(
        "--val_json",
        default="DLCV_Final1/val.json",
        help="Optional validation annotations path.",
    )
    parser.add_argument("--save_path", default="models/question_classifier.pt", help="Where to save the model.")
    parser.add_argument("--vocab_size", type=int, default=8000)
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument(
        "--model",
        choices=["bow", "attention"],
        default="bow",
        help="Backbone type. 'attention' uses a small Transformer encoder + attention pooling.",
    )
    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=128,
        help="Max tokens kept per sample (for attention model).",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument(
        "--max_train",
        type=int,
        default=None,
        help="Limit train items for quick runs. Leave unset for full dataset.",
    )
    parser.add_argument(
        "--max_val",
        type=int,
        default=None,
        help="Limit val items for quick runs. Leave unset for full dataset.",
    )
    args = parser.parse_args()

    Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
    train_classifier(
        train_path=args.train_json,
        val_path=args.val_json,
        save_path=args.save_path,
        vocab_size=args.vocab_size,
        embed_dim=args.embed_dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_train=args.max_train,
        max_val=args.max_val,
        model_type=args.model,
        max_seq_len=args.max_seq_len,
    )


if __name__ == "__main__":
    main()
