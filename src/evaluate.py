"""Evaluacion de ViT-Base en test limpio y en el set de robustez."""
import argparse
import csv
import io
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import DBImageDataset, robustness_datasets, make_train_val_test_datasets
from model import build_model
from transforms import eval_transform


def run_inference(model, loader, device):
    model.eval()
    probs, preds, targets = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            out = model(x)
            p = torch.softmax(out, dim=1)[:, 1]
            probs.extend(p.cpu().tolist())
            preds.extend(out.argmax(1).cpu().tolist())
            targets.extend(y.tolist() if torch.is_tensor(y) else list(y))
    return np.array(probs), np.array(preds), np.array(targets)


def compute_metrics(probs, preds, targets):
    metrics = {
        "n": int(len(targets)),
        "accuracy": float(accuracy_score(targets, preds)),
        "precision_macro": float(precision_score(targets, preds, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(targets, preds, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(targets, preds, average="macro", zero_division=0)),
        "f1_si": float(f1_score(targets, preds, pos_label=1, zero_division=0)),
        "recall_si": float(recall_score(targets, preds, pos_label=1, zero_division=0)),
        "precision_si": float(precision_score(targets, preds, pos_label=1, zero_division=0)),
    }
    try:
        metrics["auc_roc"] = float(roc_auc_score(targets, probs))
    except ValueError:
        metrics["auc_roc"] = None
    cm = confusion_matrix(targets, preds, labels=[0, 1])
    metrics["confusion_matrix"] = cm.tolist()  # [[TN, FP],[FN, TP]]
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model = build_model(cfg["num_classes"], pretrained=False, model_name=cfg["model_name"])
    state = torch.load(cfg["checkpoint_path"], map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    from torch.utils.data import DataLoader

    et = eval_transform()
    # test limpio
    _, _, test_ds = make_train_val_test_datasets(cfg["dataset_db"], et, et)
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False,
                            num_workers=cfg["num_workers"])
    probs, preds, targets = run_inference(model, test_loader, device)
    test_metrics = compute_metrics(probs, preds, targets)
    print("TEST LIMPIO:", json.dumps({k: v for k, v in test_metrics.items()
                                     if k != "confusion_matrix"}, indent=2))
    print("Confusion matrix (TN,FP / FN,TP):", test_metrics["confusion_matrix"])

    os.makedirs(cfg["results_dir"], exist_ok=True)
    with open(os.path.join(cfg["results_dir"], "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)

    # robustez
    rds = robustness_datasets(cfg["robustness_db"], et)
    rows = []
    for name, ds in rds.items():
        loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False,
                            num_workers=cfg["num_workers"])
        p, pr, tg = run_inference(model, loader, device)
        m = compute_metrics(p, pr, tg)
        m["distortion"] = name
        rows.append(m)
        print(f"{name}: acc={m['accuracy']:.4f} f1={m['f1_macro']:.4f} "
              f"recall_si={m['recall_si']:.4f} auc={m['auc_roc']}")

    # guardar CSV
    csv_path = os.path.join(cfg["results_dir"], "robustness.csv")
    fieldnames = ["distortion", "n", "accuracy", "precision_macro", "recall_macro",
                  "f1_macro", "f1_si", "recall_si", "precision_si", "auc_roc"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fieldnames})
    # guardar json completo
    with open(os.path.join(cfg["results_dir"], "robustness.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print("Resultados guardados en", cfg["results_dir"])


if __name__ == "__main__":
    main()
