"""Genera figuras del informe a partir de resultados reales del repositorio."""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TINY = "results/vit_tiny"
BASE = "results/vit_base"
OUT = "docs/figuras"
os.makedirs(OUT, exist_ok=True)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---- Curvas de entrenamiento ViT-Tiny ----
hist = load_json(os.path.join(TINY, "train_history.json"))
epochs = list(range(1, len(hist) + 1))
tr_loss = [h["train_loss"] for h in hist]
va_loss = [h["val_loss"] for h in hist]
va_acc = [h["val_acc"] for h in hist]
va_f1 = [h["val_f1"] for h in hist]
phase2_start = next((i + 1 for i, h in enumerate(hist) if h["phase"] == 2), None)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(epochs, tr_loss, marker="o", label="Train loss")
axes[0].plot(epochs, va_loss, marker="s", label="Val loss")
axes[0].set_xlabel("Epoca")
axes[0].set_ylabel("Cross-Entropy")
axes[0].set_title("Perdida de entrenamiento y validacion")
axes[0].legend()
axes[0].grid(alpha=0.3)
axes[1].plot(epochs, va_acc, marker="o", label="Val accuracy")
axes[1].plot(epochs, va_f1, marker="s", label="Val F1 macro")
axes[1].set_xlabel("Epoca")
axes[1].set_ylabel("Valor")
axes[1].set_title("Metricas de validacion")
axes[1].legend()
axes[1].grid(alpha=0.3)
if phase2_start:
    for ax in axes:
        ax.axvline(phase2_start - 0.5, color="gray", linestyle="--", alpha=0.7)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_curvas_tiny.png"), dpi=160)
plt.close(fig)

# ---- Matriz de confusion ViT-Tiny ----
m = load_json(os.path.join(TINY, "test_metrics.json"))
cm = np.array(m["confusion_matrix"])
fig, ax = plt.subplots(figsize=(4.6, 4))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["Pred: no", "Pred: si"])
ax.set_yticklabels(["Real: no", "Real: si"])
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
ax.set_title("Matriz de confusion - ViT-Tiny (test)")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_matriz_confusion_tiny.png"), dpi=160)
plt.close(fig)

# ---- Robustez por distorsion ----
rows = list(csv.DictReader(open(os.path.join(TINY, "robustness.csv"), encoding="utf-8")))
base_rows = list(csv.DictReader(open(os.path.join(BASE, "robustness.csv"), encoding="utf-8")))
names = [r["distortion"].replace("_", " ") for r in rows]
x = np.arange(len(names))
tiny_acc = [float(r["accuracy"]) for r in rows]
base_acc = [float(r["accuracy"]) for r in base_rows]
fig, ax = plt.subplots(figsize=(10, 4.2))
w = 0.38
ax.bar(x - w / 2, base_acc, w, label="ViT-Base", color="#4C72B0")
ax.bar(x + w / 2, tiny_acc, w, label="ViT-Tiny", color="#DD8452")
ax.set_xticks(x)
ax.set_xticklabels(names, rotation=15, ha="right")
ax.set_ylabel("Accuracy")
ax.set_ylim(0.85, 1.0)
ax.set_title("Accuracy bajo distorsiones (test_robustez.db)")
ax.legend()
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_robustez_tiny.png"), dpi=160)
plt.close(fig)

# ---- Comparativa Tiny vs Base en test limpio ----
keys = ["accuracy", "recall_si", "precision_si", "f1_macro", "auc_roc"]
labels = ["Accuracy", "Recall (si)", "Precision (si)", "F1 macro", "AUC-ROC"]
mb = load_json(os.path.join(BASE, "test_metrics.json"))
tiny = [m[k] for k in keys]
base = [mb[k] for k in keys]
fig, ax = plt.subplots(figsize=(10, 4.2))
x = np.arange(len(keys))
ax.bar(x - w / 2, base, w, label="ViT-Base", color="#4C72B0")
ax.bar(x + w / 2, tiny, w, label="ViT-Tiny", color="#DD8452")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0.85, 1.0)
ax.set_ylabel("Valor")
ax.set_title("Comparativa ViT-Base vs ViT-Tiny (test limpio)")
ax.legend()
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_comparativa_tiny_base.png"), dpi=160)
plt.close(fig)

print("Figuras generadas en", OUT)
for f in sorted(os.listdir(OUT)):
    print(" -", f)
