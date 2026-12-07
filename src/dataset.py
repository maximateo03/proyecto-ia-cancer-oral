"""Lectura de imagenes desde SQLite hacia PyTorch Datasets."""
import io
import sqlite3

import torch
from PIL import Image
from torch.utils.data import Dataset


class DBImageDataset(Dataset):
    """Dataset generico que lee (blob, label) desde una tabla SQLite.

    db_path: ruta al .db
    table:   nombre de la tabla
    where:   clausula WHERE opcional (sin la palabra WHERE)
    params:  parametros para la clausula WHERE
    label_col/blob_col: nombres de columnas
    transform: callable sobre PIL.Image -> tensor
    """

    def __init__(
        self,
        db_path,
        table,
        where=None,
        params=(),
        label_col="label_num",
        blob_col="datos_blob",
        transform=None,
    ):
        self.db_path = db_path
        self.transform = transform
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        sql = f"SELECT {blob_col}, {label_col} FROM {table}"
        if where:
            sql += " WHERE " + where
        rows = cur.execute(sql, params).fetchall()
        conn.close()
        self.samples = [(blob, int(label)) for blob, label in rows]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        blob, label = self.samples[idx]
        img = Image.open(io.BytesIO(blob)).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def make_train_val_test_datasets(db_path, train_transform, eval_transform):
    """Devuelve datasets (train, val, test) filtrando por conjunto."""
    train_ds = DBImageDataset(
        db_path, "imagenes", where='conjunto = "train"',
        transform=train_transform,
    )
    val_ds = DBImageDataset(
        db_path, "imagenes", where='conjunto = "val"',
        transform=eval_transform,
    )
    test_ds = DBImageDataset(
        db_path, "imagenes", where='conjunto = "test"',
        transform=eval_transform,
    )
    return train_ds, val_ds, test_ds


def robustness_datasets(db_path, eval_transform):
    """Devuelve dict {tipo_distorsion: Dataset} desde test_robustez.db."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    types = [r[0] for r in cur.execute(
        "SELECT DISTINCT tipo_distorsion FROM test_aumentado ORDER BY tipo_distorsion"
    ).fetchall()]
    conn.close()
    out = {}
    for t in types:
        out[t] = DBImageDataset(
            db_path, "test_aumentado",
            where="tipo_distorsion = ?",
            params=(t,),
            transform=eval_transform,
        )
    return out
