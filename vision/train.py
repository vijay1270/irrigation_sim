"""Training, evaluation, confidence calibration, and plotting utilities."""
from __future__ import annotations

import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score

from vision.model import WaterStressCNN
from vision.dataset import CLASSES


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)


def _augment_batch(x: torch.Tensor, seed: int | None = None) -> torch.Tensor:
    """Light augmentation applied on tensors.

    Uses small brightness/contrast jitter, horizontal flips, and random
    erasing. It is intentionally conservative for leaf imagery.
    """
    if seed is not None:
        torch.manual_seed(seed)
    if torch.rand(()) < 0.5:
        x = torch.flip(x, dims=[3])
    if torch.rand(()) < 0.3:
        scale = 0.9 + 0.2 * torch.rand((x.size(0), 1, 1, 1), device=x.device)
        x = torch.clamp(x * scale, 0, 1)
    if torch.rand(()) < 0.25:
        contrast = 0.9 + 0.2 * torch.rand((x.size(0), 1, 1, 1), device=x.device)
        mean = x.mean(dim=(2, 3), keepdim=True)
        x = torch.clamp((x - mean) * contrast + mean, 0, 1)
    if torch.rand(()) < 0.20:
        h, w = x.shape[-2:]
        rh = max(2, int(h * (0.05 + 0.08 * torch.rand(()).item())))
        rw = max(2, int(w * (0.05 + 0.08 * torch.rand(()).item())))
        y0 = int(torch.randint(0, max(1, h - rh + 1), (1,)).item())
        x0 = int(torch.randint(0, max(1, w - rw + 1), (1,)).item())
        x[:, :, y0:y0 + rh, x0:x0 + rw] = 0
    return x


def to_tensor_dataset(X, y):
    Xt = torch.tensor(X, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    yt = torch.tensor(y, dtype=torch.long)
    return TensorDataset(Xt, yt)


def _class_weights(y, n_classes):
    counts = np.bincount(y, minlength=n_classes).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1) / n_classes
    return torch.tensor(weights, dtype=torch.float32)


def train_model(X_train, y_train, X_val, y_val, epochs=50, batch_size=32,
                patience=10, lr=5e-4, seed=0, device="cpu", use_class_weights=True):
    set_seed(seed)
    model = WaterStressCNN(num_classes=len(CLASSES)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
    weights = _class_weights(y_train, len(CLASSES)).to(device) if use_class_weights else None
    crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.02)

    train_loader = DataLoader(to_tensor_dataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(to_tensor_dataset(X_val, y_val), batch_size=batch_size, shuffle=False)
    best_val_loss = float("inf")
    best_state = None
    best_epoch = 1
    epochs_no_improve = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = correct = n = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            xb = _augment_batch(xb)
            opt.zero_grad(set_to_none=True)
            out = model(xb)
            loss = crit(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            loss_sum += loss.item() * xb.size(0)
            correct += (out.argmax(1) == yb).sum().item()
            n += xb.size(0)
        train_loss, train_acc = loss_sum / n, correct / n

        model.eval()
        vloss = vcorrect = vn = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                loss = crit(out, yb)
                vloss += loss.item() * xb.size(0)
                vcorrect += (out.argmax(1) == yb).sum().item()
                vn += xb.size(0)
        val_loss, val_acc = vloss / vn, vcorrect / vn
        sched.step(val_loss)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc, "lr": opt.param_groups[0]["lr"]})
        print(f"seed={seed} epoch={epoch:02d} train_acc={train_acc:.4f} val_acc={val_acc:.4f} val_loss={val_loss:.4f}")

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


def predict(model, X, device="cpu"):
    model = model.to(device).eval()
    ds = to_tensor_dataset(X, np.zeros(len(X), dtype=np.int64))
    loader = DataLoader(ds, batch_size=64, shuffle=False)
    probs = []
    with torch.no_grad():
        for xb, _ in loader:
            probs.append(torch.softmax(model(xb.to(device)), dim=1).cpu().numpy())
    probs = np.concatenate(probs)
    return probs.argmax(1), probs


def expected_calibration_error(y_true, probs, n_bins=10):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    ece = 0.0
    bins = np.linspace(0, 1, n_bins + 1)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if not mask.any():
            continue
        ece += mask.mean() * abs((pred[mask] == y_true[mask]).mean() - conf[mask].mean())
    return float(ece)


def brier_score_multiclass(y_true, probs, n_classes):
    onehot = np.eye(n_classes)[y_true]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def evaluate(model, X_test, y_test, device="cpu"):
    y_pred, probs = predict(model, X_test, device=device)
    acc = float(accuracy_score(y_test, y_pred))
    prec, rec, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=list(range(len(CLASSES))), zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(CLASSES))))
    table = pd.DataFrame({"class": CLASSES, "precision": prec, "recall": rec, "f1": f1, "support": support})
    return {"accuracy": acc, "precision_macro": float(np.mean(prec)),
            "recall_macro": float(np.mean(rec)), "f1_macro": float(np.mean(f1)),
            "ece": expected_calibration_error(y_test, probs),
            "brier": brier_score_multiclass(y_test, probs, len(CLASSES)),
            "cm": cm, "table": table, "probs": probs, "y_pred": y_pred}


def evaluate_and_report(model, X_test, y_test, out_dir="outputs", device="cpu"):
    os.makedirs(out_dir, exist_ok=True)
    res = evaluate(model, X_test, y_test, device=device)
    res["table"].to_csv(os.path.join(out_dir, "table_confusion.csv"), index=False)
    cm = res["cm"]
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES))); ax.set_xticklabels(CLASSES, rotation=20)
    ax.set_yticks(range(len(CLASSES))); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Leakage-safe test confusion matrix (accuracy={res['accuracy']*100:.1f}%)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = cm[i, j] / max(cm[i].sum(), 1) * 100
            ax.text(j, i, f"{cm[i,j]}\n({pct:.1f}%)", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig5_confusion_matrix.png"), dpi=300)
    plt.close(fig)
    return res["accuracy"], res["cm"], res["table"], res["probs"], res["y_pred"]


def plot_training_curves(history_df, out_dir="outputs"):
    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    axes[0].plot(history_df["epoch"], history_df["train_acc"], label="Train")
    axes[0].plot(history_df["epoch"], history_df["val_acc"], label="Validation")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy"); axes[0].legend(); axes[0].set_title("Accuracy")
    axes[1].plot(history_df["epoch"], history_df["train_loss"], label="Train")
    axes[1].plot(history_df["epoch"], history_df["val_loss"], label="Validation")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss"); axes[1].legend(); axes[1].set_title("Loss")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "fig4_training_curves.png"), dpi=300); plt.close(fig)
