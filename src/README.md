# `src/` — Documentación técnica

Esta carpeta implementa el pipeline completo del proyecto: lectura de imágenes
desde SQLite, preprocesamiento, entrenamiento en dos fases, evaluación en test
limpio y bajo distorsiones, y medición de eficiencia. Los scripts se ejecutan
desde la raíz del repositorio.

## Organización

| Archivo | Responsabilidad |
|---|---|
| `prepare_data.py` | Construye `dataset.db` desde carpetas de imágenes |
| `dataset.py` | Convierte tablas SQLite en `Dataset` de PyTorch |
| `transforms.py` | Define el preprocesamiento y el aumento de datos |
| `model.py` | Construye modelos de `timm` y gestiona el congelado |
| `train.py` | Entrena en dos fases y guarda checkpoints e historial |
| `evaluate.py` | Calcula métricas en test limpio y robustez |
| `benchmark.py` | Mide parámetros, tamaño, latencia y throughput |
| `make_figures.py` | Genera las figuras comparativas del informe |
| `make_figures_tiny.py` | Genera las figuras específicas de ViT-Tiny |

## Flujo de ejecución

```text
data/raw → prepare_data.py → dataset.db

dataset.db → dataset.py → transforms.py → train.py → models/*.pt
                                              ↓
                                       results/*/train_history.json

models/*.pt + dataset.db        → evaluate.py → test_metrics.json
models/*.pt + test_robustez.db  → evaluate.py → robustness.{csv,json}
models/*.pt + dataset.db        → benchmark.py → stdout
results/*                       → make_figures*.py → docs/figuras/*.png
```

## Módulos

### `prepare_data.py`

Construye `dataset.db` a partir de dos carpetas de imágenes (`no/` y `si/`).
Valida que el total sea de 1 135 imágenes, realiza una división estratificada
con semilla 42 (797/112/226) y escribe la tabla `imagenes`. También genera
`data/split_manifest.csv` con el MD5 de cada imagen para auditar la asignación.

```bash
python src/prepare_data.py --raw data/raw --out dataset.db --seed 42
```

### `dataset.py`

`DBImageDataset` lee una tabla SQLite y almacena en memoria pares
`(blob, etiqueta)`. En cada acceso decodifica la imagen, la convierte a RGB y
aplica el transform correspondiente. `make_train_val_test_datasets` filtra por
la columna `conjunto`; `robustness_datasets` devuelve un dataset por cada valor
de `tipo_distorsion`. La lectura completa en memoria es viable para las 1 135
imágenes del proyecto.

### `transforms.py`

El entrenamiento redimensiona el lado corto a 256 píxeles, recorta aleatoriamente
a 224×224, aplica volteo horizontal y `ColorJitter`, y normaliza con la media y
desviación de ImageNet. La validación, el test y la robustez usan recorte central
y no aplican aumento. La entrada resultante es un tensor `[3, 224, 224]`.

### `model.py`

`build_model` crea un modelo de `timm` con `num_classes=2` y pesos ImageNet
opcionales. `freeze_backbone` congela todo excepto la cabeza, `unfreeze_all`
descongela el modelo completo y `count_trainable` informa el número de parámetros
entrenables.

La detección de la cabeza se basa en el nombre `head`, que corresponde a los
modelos ViT. En EfficientNet-B0 la cabeza se llama `classifier`, por lo que esta
función requerirá una corrección antes de utilizar ese modelo. La limitación está
documentada en el estado del proyecto del README principal.

### `train.py`

El entrenamiento tiene dos fases. En la primera se congela el backbone y se
entrena solo la cabeza durante tres épocas. En la segunda se descongela el modelo
y se ajusta con `AdamW`, una tasa de aprendizaje menor para el backbone que para
la cabeza y un planificador coseno sobre el total de pasos. Se monitoriza el F1
macro de validación, se guarda el mejor checkpoint y se aplica parada temprana
con paciencia de cinco épocas.

El checkpoint contiene únicamente el `state_dict`, sin optimizador ni estado del
planificador, por lo que no permite reanudar un entrenamiento interrumpido. El
historial se guarda en `results/<modelo>/train_history.json` con una entrada por
época y fase.

### `evaluate.py`

Carga un checkpoint, evalúa el conjunto de prueba y calcula exactitud,
sensibilidad, especificidad, precisión, F1 macro y AUC-ROC a partir de la matriz
de confusión. Repite el cálculo para cada distorsión de `test_robustez.db`.
Genera `test_metrics.json`, `robustness.csv` y `robustness.json`. No guarda
predicciones por imagen ni curvas ROC.

### `benchmark.py`

Carga un checkpoint y mide el número de parámetros, el tamaño del archivo y la
latencia con lotes de 1 y 32 sobre el conjunto de prueba. El tiempo incluye la
carga y el preprocesamiento de las imágenes, por lo que debe interpretarse como
latencia extremo a extremo y no como tiempo puro de inferencia. Actualmente lee
`config_tiny.json`; la opción `--config` se incorporará junto con EfficientNet-B0.

### `make_figures.py` y `make_figures_tiny.py`

Leen los resultados de `results/` y generan las figuras del informe en
`docs/figuras/`. `make_figures.py` compara ViT-Base y ViT-Tiny;
`make_figures_tiny.py` produce las figuras específicas de ViT-Tiny. Ambos usan el
backend `Agg` de Matplotlib y no requieren pantalla.

## Contrato de datos

`dataset.db` contiene la tabla `imagenes` con las columnas `id`, `etiqueta`
(`si`/`no`), `label_num` (1/0), `conjunto` (`train`/`val`/`test`),
`nombre_archivo` y `datos_blob`. `test_robustez.db` contiene la tabla
`test_aumentado` con `id`, `id_original`, `tipo_distorsion`, `etiqueta`,
`label_num`, `nombre_archivo` y `datos_blob`.

## Decisiones de diseño

- **Dos fases.** El calentamiento de la cabeza con el backbone congelado evita
  que los gradientes iniciales desestabilicen los pesos preentrenados.
- **F1 macro.** Se usa como criterio de selección porque resume el equilibrio
  entre ambas clases y evita que la exactitud oculte un mal desempeño en la clase
  minoritaria.
- **Clase positiva `si`.** Sensibilidad y especificidad se interpretan desde el
  costo clínico de los falsos negativos.
- **Sin pesos de clase.** La pérdida es entropía cruzada sin ponderación; el
  desbalance se analiza a través de las métricas por clase.
- **Reproducibilidad.** La semilla se fija en 42, pero no se activa el modo
  determinista de cuDNN. La evaluación con checkpoints fijos es determinista; el
  reentrenamiento no lo es necesariamente.

## Trazabilidad con el informe

| Sección del informe | Implementación |
|---|---|
| Preprocesamiento y aumento de datos | `transforms.py` |
| Arquitectura y configuración | `model.py`, `train.py` |
| Métricas de evaluación | `evaluate.py` |
| Implementación y reproducibilidad | Todos los módulos |
| Robustez | `dataset.py`, `evaluate.py` |

## Referencias internas

- [`README.md`](../README.md): instalación, resultados y reproducibilidad.
- [`CONFIGS.md`](../CONFIGS.md): descripción de los hiperparámetros.
- `docs/main.pdf`: informe final.
