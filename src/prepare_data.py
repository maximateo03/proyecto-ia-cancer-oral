"""Construye dataset.db a partir de carpetas de imágenes.

Estructura esperada:
    data/raw/no/*.jpg
    data/raw/si/*.jpg

Uso:
    python src/prepare_data.py --raw data/raw --out dataset.db --seed 42
"""
import argparse
import csv
import hashlib
import sqlite3
from pathlib import Path

from sklearn.model_selection import train_test_split

LABEL_MAP = {"no": 0, "si": 1}
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".jfif"}
SPLITS = {"train": 797, "val": 112, "test": 226}
TOTAL = sum(SPLITS.values())


def collect(raw: Path):
    items = []
    for folder, label in LABEL_MAP.items():
        for path in sorted((raw / folder).rglob("*")):
            if path.suffix.lower() in EXTS:
                items.append((path, label))
    if len(items) != TOTAL:
        raise SystemExit(f"Se esperaban {TOTAL} imágenes, se encontraron {len(items)}")
    return items


def write_manifest(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "etiqueta", "label_num", "conjunto", "nombre_archivo", "md5"])
        for id_, et, ln, conj, nombre, blob in rows:
            w.writerow([id_, et, ln, conj, nombre, hashlib.md5(blob).hexdigest()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("dataset.db"))
    ap.add_argument("--manifest", type=Path, default=Path("data/split_manifest.csv"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    items = collect(args.raw)
    labels = [label for _, label in items]
    train, rest = train_test_split(
        items, train_size=SPLITS["train"], stratify=labels, random_state=args.seed
    )
    val, test = train_test_split(
        rest, train_size=SPLITS["val"],
        stratify=[label for _, label in rest], random_state=args.seed,
    )

    if args.out.exists():
        args.out.unlink()
    conn = sqlite3.connect(args.out)
    conn.execute("""
        CREATE TABLE imagenes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            etiqueta TEXT NOT NULL,
            label_num INTEGER NOT NULL,
            conjunto TEXT NOT NULL,
            nombre_archivo TEXT,
            datos_blob BLOB NOT NULL
        )
    """)
    for split, rows in (("train", train), ("val", val), ("test", test)):
        for path, label in rows:
            conn.execute(
                "INSERT INTO imagenes "
                "(etiqueta, label_num, conjunto, nombre_archivo, datos_blob) "
                "VALUES (?, ?, ?, ?, ?)",
                ("si" if label else "no", label, split, path.name, path.read_bytes()),
            )
    conn.commit()

    rows = conn.execute(
        "SELECT id, etiqueta, label_num, conjunto, nombre_archivo, datos_blob "
        "FROM imagenes ORDER BY id"
    )
    write_manifest(args.manifest, rows)
    conn.close()

    print(f"OK: {len(train)} train / {len(val)} val / {len(test)} test -> {args.out}")
    print(f"Manifiesto: {args.manifest}")


if __name__ == "__main__":
    main()
