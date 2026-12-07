# Configuraciones experimentales

Los archivos `config_*.json` reúnen los hiperparámetros y las rutas de cada
experimento. Su objetivo es que un mismo código pueda reproducir los modelos sin
modificar los scripts. Todas las rutas son relativas al directorio desde el que
se ejecuta el comando; se recomienda ejecutar siempre desde la raíz del
repositorio.

## Archivos

| Archivo | Modelo | Batch | Checkpoint | Resultados |
|---|---|---:|---|---|
| `config_tiny.json` | `vit_tiny_patch16_224` | 32 | `models/vit_tiny_best.pt` | `results/vit_tiny/` |
| `config_base.json` | `vit_base_patch16_224` | 16 | `models/vit_base_best.pt` | `results/vit_base/` |
| `config_efficientnet.json` (propuesto) | `efficientnet_b0` | 32 | `models/efficientnet_b0_best.pt` | `results/efficientnet_b0/` |

`config_efficientnet.json` es la configuración prevista para EfficientNet-B0 y se
incorporará cuando finalice la implementación de ese pipeline. Hasta entonces,
los experimentos reproducibles son ViT-Tiny y ViT-Base.

## Campos

| Grupo | Clave | Función |
|---|---|---|
| Modelo | `model_name` | Arquitectura de `timm` |
| Modelo | `num_classes` | Número de clases (2) |
| Modelo | `class_names` | Nombres de clase; informativo |
| Entrenamiento | `seed` | Semilla global |
| Entrenamiento | `batch_size` | Tamaño de lote |
| Entrenamiento | `num_workers` | Workers del DataLoader |
| Entrenamiento | `epochs_phase1` | Épocas con backbone congelado |
| Entrenamiento | `epochs_phase2` | Épocas de ajuste fino |
| Entrenamiento | `lr_head_phase1` | Tasa de aprendizaje de la cabeza en fase 1 |
| Entrenamiento | `lr_backbone_phase2` | Tasa de aprendizaje del backbone en fase 2 |
| Entrenamiento | `lr_head_phase2` | Tasa de aprendizaje de la cabeza en fase 2 |
| Entrenamiento | `weight_decay` | Regularización de AdamW |
| Entrenamiento | `patience` | Paciencia de la parada temprana |
| Entrenamiento | `warmup_epochs` | No implementado; sin efecto |
| Datos | `dataset_db` | Base de imágenes |
| Datos | `robustness_db` | Base de distorsiones |
| Salidas | `checkpoint_path` | Ruta del checkpoint |
| Salidas | `results_dir` | Carpeta de resultados |

`class_names` y `warmup_epochs` no son leídos por el código. El primero se
conserva como documentación de la codificación de clases; el segundo es un
vestigio de una versión anterior. El calentamiento efectivo corresponde a la
fase 1 con el backbone congelado.

## Comparación

| Clave | EfficientNet-B0 | ViT-Tiny | ViT-Base |
|---|---|---|---|
| `model_name` | `efficientnet_b0` | `vit_tiny_patch16_224` | `vit_base_patch16_224` |
| `batch_size` | 32 | 32 | 16 |
| `checkpoint_path` | `models/efficientnet_b0_best.pt` | `models/vit_tiny_best.pt` | `models/vit_base_best.pt` |
| `results_dir` | `results/efficientnet_b0` | `results/vit_tiny` | `results/vit_base` |
| Parámetros | 4 010 110 | 5 524 802 | 85 800 194 |

El resto de los campos es común. Las tasas de aprendizaje, el peso de
regularización, la paciencia y la semilla se mantienen constantes para que la
comparación sea atribuible a la arquitectura y no a cambios en el protocolo de
entrenamiento.

## Ejemplo

```json
{
  "model_name": "vit_tiny_patch16_224",
  "num_classes": 2,
  "class_names": ["no", "si"],
  "seed": 42,
  "batch_size": 32,
  "num_workers": 0,
  "epochs_phase1": 3,
  "epochs_phase2": 25,
  "lr_head_phase1": 0.001,
  "lr_backbone_phase2": 0.00001,
  "lr_head_phase2": 0.0001,
  "weight_decay": 0.05,
  "patience": 5,
  "warmup_epochs": 2,
  "dataset_db": "dataset.db",
  "robustness_db": "test_robustez.db",
  "checkpoint_path": "models/vit_tiny_best.pt",
  "results_dir": "results/vit_tiny"
}
```

## Buenas prácticas

- Ejecutar los scripts desde la raíz: las rutas son relativas al directorio de
  trabajo.
- No reutilizar `checkpoint_path` ni `results_dir` entre modelos; se
  sobrescribirían resultados.
- Mantener `batch_size` y `epochs_phase2` si se comparan arquitecturas, porque
  modifican el número de pasos y el planificador coseno.
- Usar `num_workers: 0` en Windows para evitar problemas con los procesos del
  DataLoader.
- Si se cambia `model_name`, actualizar también `checkpoint_path` y
  `results_dir`, y comprobar que el checkpoint corresponde a esa arquitectura.
- El optimizador, el planificador, la pérdida y los transforms están fijados en
  `train.py` y `transforms.py`; no se controlan desde el JSON.

## Errores frecuentes

| Error | Causa | Solución |
|---|---|---|
| `optimizer got an empty parameter list` | EfficientNet usa `classifier`, no `head` | Esperar la corrección del pipeline o usar ViT |
| `Error(s) in loading state_dict` | `model_name` no coincide con el checkpoint | Usar el config correspondiente |
| `FileNotFoundError` | Ruta relativa ejecutada desde otra carpeta | Ejecutar desde la raíz |
| `CUDA out of memory` | `batch_size` alto | Reducirlo a 16 u 8 |
