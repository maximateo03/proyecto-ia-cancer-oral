"""Figuras exclusivas de ViT-Tiny para el informe centrado en metricas."""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TINY = "results/vit_tiny"
OUT = "docs/figuras"
os.makedirs(OUT, exist_ok=True)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


m = load_json(os.path.join(TINY, "test_metrics.json"))
cm = np.array(m["confusion_matrix"])
tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
sens = tp / (tp + fn)
spec = tn / (tn + fp)
prec = tp / (tp + fp)
npv = tn / (tn + fn)

# ---- Barras de metricas en test limpio ----
names = ["Exactitud", "Sensibilidad", "Especificidad", "Precision", "F1 macro", "AUC-ROC"]
vals = [m["accuracy"], sens, spec, prec, m["f1_macro"], m["auc_roc"]]
colors = ["#4C72B0", "#C44E52", "#55A868", "#8172B2", "#CCB974", "#64B5CD"]
fig, ax = plt.subplots(figsize=(9.5, 4.2))
bars = ax.bar(names, vals, color=colors)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}",
            ha="center", va="bottom", fontsize=9)
ax.set_ylim(0.85, 1.02)
ax.set_ylabel("Valor")
ax.set_title("ViT-Tiny: metricas en el conjunto de prueba limpio (n=226)")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_tiny_metricas.png"), dpi=160)
plt.close(fig)

# ---- Robustez: exactitud, sensibilidad y especificidad por distorsion ----
rows = list(csv.DictReader(open(os.path.join(TINY, "robustness.csv"), encoding="utf-8")))
labels = [r["distortion"].replace("_", " ") for r in rows]
acc = [float(r["accuracy"]) for r in rows]
sen = [float(r["recall_si"]) for r in rows]
esp = []
for r in rows:
    # recuperar la matriz de confusion desde robustness.json
    pass

rob = load_json(os.path.join(TINY, "robustness.json"))
for item in rob:
    c = np.array(item["confusion_matrix"])
    esp.append(c[0, 0] / (c[0, 0] + c[0, 1]))

x = np.arange(len(labels))
w = 0.26
fig, ax = plt.subplots(figsize=(10, 4.4))
ax.bar(x - w, acc, w, label="Exactitud", color="#4C72B0")
ax.bar(x, sen, w, label="Sensibilidad", color="#C44E52")
ax.bar(x + w, esp, w, label="Especificidad", color="#55A868")
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=15, ha="right")
ax.set_ylim(0.84, 1.0)
ax.set_ylabel("Valor")
ax.set_title("ViT-Tiny bajo distorsiones: exactitud, sensibilidad y especificidad")
ax.legend(ncol=3)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_tiny_robustez_metricas.png"), dpi=160)
plt.close(fig)

print("Figuras Tiny generadas en", OUT)
for f in ["fig_tiny_metricas.png", "fig_tiny_robustez_metricas.png"]:
    print(" -", f, os.path.exists(os.path.join(OUT, f)))
