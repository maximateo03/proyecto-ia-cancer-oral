"""Entrenamiento de ViT-Base con warm-up + fine-tuning."""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

# permitir imports locales
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import make_train_val_test_datasets
from model import build_model, freeze_backbone, unfreeze_all, count_trainable
from transforms import eval_transform, train_transform


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_val(model, loader, device):
    model.eval()
    preds, targets = [], []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total_loss += criterion(out, y).item() * x.size(0)
            preds.extend(out.argmax(1).cpu().tolist())
            targets.extend(y.cpu().tolist())
    f1 = f1_score(targets, preds, average="macro", zero_division=0)
    acc = (np.array(preds) == np.array(targets)).mean() if targets else 0.0
    return total_loss / max(len(targets), 1), acc, f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)

    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_ds, val_ds, _ = make_train_val_test_datasets(
        cfg["dataset_db"], train_transform(), eval_transform()
    )
    print("Train:", len(train_ds), "Val:", len(val_ds))

    train_loader = DataLoader(
        train_ds, batch_size=cfg["batch_size"], shuffle=True,
        num_workers=cfg["num_workers"],
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["batch_size"], shuffle=False,
        num_workers=cfg["num_workers"],
    )

    model = build_model(cfg["num_classes"], pretrained=True, model_name=cfg["model_name"])
    model.to(device)

    criterion = nn.CrossEntropyLoss()

    os.makedirs(os.path.dirname(cfg["checkpoint_path"]) or ".", exist_ok=True)
    best_f1 = -1.0
    history = []

    # ---- Fase 1: warm-up (solo cabeza) ----
    freeze_backbone(model)
    print("Fase 1 - entrenables:", count_trainable(model))
    opt = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg["lr_head_phase1"], weight_decay=cfg["weight_decay"],
    )
    for ep in range(1, cfg["epochs_phase1"] + 1):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            opt.step()
            running += loss.item() * x.size(0)
        tr_loss = running / len(train_ds)
        va_loss, va_acc, va_f1 = evaluate_val(model, val_loader, device)
        print(f"[P1] ep {ep}/{cfg['epochs_phase1']} train_loss={tr_loss:.4f} "
              f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} val_f1={va_f1:.4f}")
        history.append({"phase": 1, "epoch": ep, "train_loss": tr_loss,
                        "val_loss": va_loss, "val_acc": va_acc, "val_f1": va_f1})
        if va_f1 > best_f1:
            best_f1 = va_f1
            torch.save(model.state_dict(), cfg["checkpoint_path"])
            print("  -> mejor checkpoint guardado (f1=%.4f)" % best_f1)

    # ---- Fase 2: fine-tuning completo ----
    unfreeze_all(model)
    print("Fase 2 - entrenables:", count_trainable(model))
    backbone_params = [p for n, p in model.named_parameters() if "head" not in n]
    head_params = [p for n, p in model.named_parameters() if "head" in n]
    opt = torch.optim.AdamW(
        [{"params": backbone_params, "lr": cfg["lr_backbone_phase2"]},
         {"params": head_params, "lr": cfg["lr_head_phase2"]}],
        weight_decay=cfg["weight_decay"],
    )
    total_steps = cfg["epochs_phase2"] * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    best_f1_p2 = best_f1
    no_improve = 0
    for ep in range(1, cfg["epochs_phase2"] + 1):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            opt.step()
            scheduler.step()
            running += loss.item() * x.size(0)
        tr_loss = running / len(train_ds)
        va_loss, va_acc, va_f1 = evaluate_val(model, val_loader, device)
        print(f"[P2] ep {ep}/{cfg['epochs_phase2']} train_loss={tr_loss:.4f} "
              f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} val_f1={va_f1:.4f}")
        history.append({"phase": 2, "epoch": ep, "train_loss": tr_loss,
                        "val_loss": va_loss, "val_acc": va_acc, "val_f1": va_f1})
        if va_f1 > best_f1_p2:
            best_f1_p2 = va_f1
            no_improve = 0
            torch.save(model.state_dict(), cfg["checkpoint_path"])
            print("  -> mejor checkpoint guardado (f1=%.4f)" % best_f1_p2)
        else:
            no_improve += 1
            if no_improve >= cfg["patience"]:
                print("Early stopping (sin mejora en %d epocas)" % cfg["patience"])
                break

    # guardar historial
    os.makedirs(cfg["results_dir"], exist_ok=True)
    with open(os.path.join(cfg["results_dir"], "train_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print("Entrenamiento finalizado. Mejor val F1:", max(best_f1, best_f1_p2))


if __name__ == "__main__":
    main()
