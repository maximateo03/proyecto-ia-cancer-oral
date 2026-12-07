# Model Card - ViT (cancer oral): Base vs Tiny

## Descripcion
Clasificadores binarios (lesion `si` vs sano `no`) basados en Vision Transformers
(`vit_base_patch16_224` y `vit_tiny_patch16_224`, pretrained ImageNet) con fine-tuning.

## Uso previsto
Apoyo a la decision clinica en imagenes orales. No sustituye diagnostico medico.

## Datos de entrenamiento
- `dataset.db`, tabla `imagenes`, split `train` (797 imagenes: 419 si / 378 no).
- Validacion: 112 imagenes (59 si / 53 no).
- Prueba: 226 imagenes (119 si / 107 no).

## Preprocesamiento
- Convertir a RGB, resize lado corto a 256, center crop 224x224, normalizacion ImageNet.

## Comparacion de resultados (test limpio)

| Metrica | ViT-Base | ViT-Tiny |
|---|---|---|
| Params | ~85.8M | ~5.5M |
| Accuracy | 0.9513 | 0.9292 |
| F1 macro | 0.9509 | 0.9291 |
| Recall (si) | 0.9916 | 0.9244 |
| Precision (si) | 0.9219 | 0.9402 |
| Specificity (no) | 0.9065 | 0.9346 |
| AUC-ROC | 0.9927 | 0.9800 |
| Mejor val F1 | 0.9551 | 0.9375 |

## Robustez (accuracy por distorsion)

| Distorsion | ViT-Base | ViT-Tiny |
|---|---|---|
| 1_limpio | 0.9381 | 0.9204 |
| 2_ruido_moderado_12dB | 0.9336 | 0.9071 |
| 3_desenfoque_foco | 0.9425 | 0.9027 |
| 4_reflejo_flash | 0.9336 | 0.9248 |
| 5_angulo_rotacion | 0.9336 | 0.9381 |

## Limitaciones
- Dataset pequeno (797 train) -> riesgo de sobreajuste.
- Imagenes de tamaño variable; resize puede perder detalle fino.
- Robustez no garantizada fuera de las 5 distorsiones evaluadas.

## Reproducibilidad
- Seed: ver config_base.json / config_tiny.json.
- Checkpoints: `models/vit_base_best.pt`, `models/vit_tiny_best.pt`.
- Resultados: `results/vit_base/`, `results/vit_tiny/`.
- Historiales: `results/vit_*/train_history.json`.
