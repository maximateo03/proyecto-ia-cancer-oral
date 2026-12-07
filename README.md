# Detección de cáncer oral: EfficientNet-B0 vs ViT-Tiny

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C)](https://pytorch.org/)
[![timm](https://img.shields.io/badge/timm-1.x-2C8EBB)](https://github.com/huggingface/pytorch-image-models)
[![Estado](https://img.shields.io/badge/estado-completo-brightgreen)](#)
[![Licencia](https://img.shields.io/badge/licencia-académica-lightgrey)](#licencia)

Comparación sistemática entre una CNN (EfficientNet-B0) y un Vision Transformer
compacto (ViT-Tiny) para la clasificación binaria de imágenes clínicas de la
cavidad oral (lesión `si` vs. tejido sano `no`), incluyendo evaluación de robustez
ante distorsiones de captura y benchmark de eficiencia computacional.

> **Aviso clínico:** este proyecto es de carácter académico. Los modelos son
> herramientas de apoyo y **no sustituyen** el diagnóstico de un profesional de
> la salud.

---

## Tabla de contenidos

- [Descripción](#descripción)
- [Pregunta de investigación e hipótesis](#pregunta-de-investigación-e-hipótesis)
- [Resultados principales](#resultados-principales)
- [Pipeline](#pipeline)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Instalación](#instalación)
- [Datos](#datos)
- [Uso](#uso)
- [Configuración experimental](#configuración-experimental)
- [Metodología](#metodología)
- [Robustez](#robustez)
- [Reproducibilidad](#reproducibilidad)
- [Documentación](#documentación)
- [Limitaciones](#limitaciones)
- [Trabajo futuro](#trabajo-futuro)
- [Autores](#autores)
- [Citación](#citación)
- [Licencia](#licencia)

---

## Descripción

La detección temprana del cáncer oral es determinante para la supervivencia del
paciente. En visión por computadora conviven dos paradigmas: las **redes
convolucionales (CNN)**, que explotan la localidad espacial y la textura, y los
**Vision Transformers (ViT)**, que modelan relaciones globales mediante
autoatención.

Este repositorio implementa y compara ambos enfoques bajo un mismo pipeline de
datos, preprocesamiento, entrenamiento y evaluación:

| Rol | Arquitectura | Backbone (`timm`) |
|---|---|---|
| Comparación principal | CNN | `efficientnet_b0` |
| Comparación principal | Vision Transformer compacto | `vit_tiny_patch16_224` |
| Referencia interna | Vision Transformer | `vit_base_patch16_224` |

Los tres modelos se entrenan con pesos preinicializados en ImageNet y
fine-tuning supervisado, y se evalúan con métricas orientadas al costo clínico
asociado a falsos negativos y falsos positivos.

---

## Pregunta de investigación e hipótesis

**Pregunta:** ¿existen casos en los que EfficientNet-B0 supere a ViT-Tiny al
clasificar imágenes de cáncer oral?

**Hipótesis:** ViT-Tiny lidera la clasificación gracias a su comprensión
contextual de la forma y la estructura de la imagen. La comparación se realiza con
exactitud, sensibilidad, especificidad, precisión, F1 macro y AUC-ROC.

---

## Resultados principales

### Conjunto de prueba limpio (n = 226)

| Métrica | EfficientNet-B0 | ViT-Tiny | ViT-Base (ref.) |
|---|---:|---:|---:|
| Parámetros | ~4.0 M | 5.5 M | 85.8 M |
| Exactitud | — | 0.9292 | 0.9513 |
| F1 macro | — | 0.9291 | 0.9509 |
| Sensibilidad (`si`) | — | 0.9244 | 0.9916 |
| Especificidad (`no`) | — | 0.9346 | 0.9065 |
| Precisión (`si`) | — | 0.9402 | 0.9219 |
| AUC-ROC | — | 0.9800 | 0.9927 |
| Mejor F1 de validación | — | 0.9375 | 0.9551 |

> Las celdas `—` se completan con `results/efficientnet_b0/test_metrics.json`.
> La tabla puede regenerarse con `python src/make_tables.py`.

### Robustez (exactitud por distorsión)

| Distorsión | EfficientNet-B0 | ViT-Tiny | ViT-Base (ref.) |
|---|---:|---:|---:|
| Limpio | — | 0.9204 | 0.9381 |
| Ruido moderado (12 dB SNR) | — | 0.9071 | 0.9336 |
| Desenfoque de foco | — | 0.9027 | 0.9425 |
| Reflejo de flash | — | 0.9248 | 0.9336 |
| Rotación de ángulo | — | 0.9381 | 0.9336 |

### Eficiencia computacional

| Indicador | EfficientNet-B0 | ViT-Tiny | ViT-Base (ref.) |
|---|---:|---:|---:|
| Parámetros totales | ~4.0 M | 5 524 802 | 85.8 M |
| Tamaño del checkpoint | — | 21.13 MB | 327.3 MB |
| Latencia, lote 1 | — | 14.507 ms/img | — |
| Latencia, lote 32 | — | 9.470 ms/img | — |
| Throughput, lote 32 | — | ~105.6 img/s | — |

Medición sobre NVIDIA RTX 3060 Laptop (6 GB), CUDA 12.4.

---

## Pipeline

```mermaid
flowchart LR
    A[dataset.db<br/>SQLite + blobs] --> B[PyTorch Dataset]
    B --> C[Preprocesamiento<br/>256 → 224 + ImageNet norm]
    C --> D[Entrenamiento 2 fases<br/>cabeza → fine-tuning]
    D --> E[Checkpoints<br/>models/*.pt]
    E --> F[Evaluación test limpio]
    E --> G[Evaluación robustez<br/>test_robustez.db]
    E --> H[Benchmark<br/>params / latencia]
    F & G & H --> I[results/]
    I --> J[Figuras y tablas]
    J --> K[docs/main.pdf]
```

1. Lectura de imágenes almacenadas como BLOB en SQLite.
2. Preprocesamiento a 224×224 con normalización ImageNet.
3. Entrenamiento en dos fases: warm-up de la cabeza y fine-tuning completo.
4. Evaluación en test limpio y en cinco condiciones de distorsión.
5. Medición de eficiencia (parámetros, tamaño, latencia, throughput).
6. Generación automática de figuras, tablas e informes.

---

## Estructura del repositorio

```
.
├── src/
│   ├── dataset.py            # SQLite -> PyTorch Dataset
│   ├── transforms.py         # resize, crop, augmentación, normalización
│   ├── model.py              # construcción de modelos con timm
│   ├── train.py              # 2 fases + early stopping + checkpoints
│   ├── evaluate.py           # test limpio + robustez -> JSON/CSV
│   ├── benchmark.py          # parámetros, tamaño, latencia y throughput
│   ├── make_figures.py       # figuras comparativas
│   ├── make_figures_tiny.py  # figuras específicas de ViT-Tiny
│   └── make_tables.py        # tablas de resultados en Markdown/LaTeX
├── notebooks/
│   ├── EDA_cáncer_oral.ipynb        # análisis exploratorio completo
│   └── EDA_cáncer_oral_local.ipynb  # EDA sobre dataset local
├── models/
│   ├── efficientnet_b0_best.pt
│   ├── vit_tiny_best.pt
│   └── vit_base_best.pt
├── results/
│   ├── efficientnet_b0/      # test_metrics, robustness, train_history
│   ├── vit_tiny/
│   └── vit_base/
├── docs/
│   ├── main.tex / main.pdf
│   ├── informe_vit_base.tex / .pdf
│   ├── referencias.bib
│   └── figuras/
├── config_efficientnet.json
├── config_tiny.json
├── config_base.json
├── requirements.txt
├── MODEL_CARD.md
└── README.md
```

---

## Instalación

Requisitos: Python 3.11 y, opcionalmente, una GPU compatible con CUDA.

```bash
git clone https://github.com/<usuario>/<repo>.git
cd <repo>

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

Para GPU, instala previamente la rueda de PyTorch correspondiente a tu versión de
CUDA desde <https://pytorch.org>. El entorno sin CUDA funciona, pero el
entrenamiento es considerablemente más lento.

Dependencias principales: `torch`, `torchvision`, `timm`, `numpy`, `pillow`,
`scikit-learn`, `matplotlib`, `pandas`.

---

## Datos

Origen: [Oral Cancer Images for Classification — Kaggle](https://www.kaggle.com/datasets/muhammadatef/oral-cancer-images-for-classification).

| Subconjunto | Clase `no` | Clase `si` | Total |
|---|---:|---:|---:|
| Entrenamiento | 378 | 419 | 797 |
| Validación | 53 | 59 | 112 |
| Prueba | 107 | 119 | 226 |
| **Total** | **538** | **597** | **1 135** |

Las imágenes presentan resoluciones heterogéneas (desde 90×89 hasta 9 248×6 936)
y formatos JPEG, PNG, JFIF y WebP.

### Bases SQLite esperadas

`dataset.db`, tabla `imagenes`:

| Columna | Descripción |
|---|---|
| `datos_blob` | imagen codificada (BLOB) |
| `label_num` | etiqueta binaria (`0` = no, `1` = si) |
| `conjunto` | `train`, `val` o `test` |

`test_robustez.db`, tabla `test_aumentado`:

| Columna | Descripción |
|---|---|
| `datos_blob` | imagen distorsionada (BLOB) |
| `label_num` | etiqueta binaria |
| `tipo_distorsion` | nombre de la condición |

Distorsiones evaluadas: `1_limpio`, `2_ruido_moderado_12dB`,
`3_desenfoque_foco`, `4_reflejo_flash`, `5_angulo_rotacion`.

> Las bases y los checkpoints no se versionan por superar el límite de 100 MB de
> GitHub. Consulta [Reproducibilidad](#reproducibilidad).

---

## Uso

Todos los comandos se ejecutan desde la raíz del proyecto.

### Entrenamiento

```bash
# EfficientNet-B0 (comparación principal)
python src/train.py --config config_efficientnet.json

# ViT-Tiny (comparación principal)
python src/train.py --config config_tiny.json

# ViT-Base (referencia interna)
python src/train.py --config config_base.json
```

En Windows con el entorno virtual:

```powershell
venv\Scripts\python.exe src/train.py --config config_tiny.json
```

El entrenamiento guarda el mejor checkpoint según F1 macro de validación en
`models/` y el historial en `results/<modelo>/train_history.json`.

### Evaluación

```bash
python src/evaluate.py --config config_efficientnet.json
python src/evaluate.py --config config_tiny.json
python src/evaluate.py --config config_base.json
```

Genera por modelo:

- `test_metrics.json` — métricas en test limpio y matriz de confusión.
- `robustness.json` / `robustness.csv` — métricas por distorsión.

### Benchmark de eficiencia

```bash
python src/benchmark.py --config config_efficientnet.json
python src/benchmark.py --config config_tiny.json
```

Reporta parámetros totales/entrenables, tamaño del checkpoint, latencia con lote
1 y 32, throughput y dispositivo utilizado.

### Figuras y tablas

```bash
python src/make_figures.py
python src/make_figures_tiny.py
python src/make_tables.py
```

### Análisis exploratorio

```bash
jupyter lab notebooks/
```

`EDA_cáncer_oral.ipynb` incluye distribución de clases, resolución de imágenes,
formatos, visualización de ejemplos y análisis de la división train/val/test.

### Documentos LaTeX

Desde `docs/` (requiere TeX Live y `biber`):

```bash
pdflatex -interaction=nonstopmode main.tex
biber main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

---

## Configuración experimental

| Hiperparámetro | EfficientNet-B0 | ViT-Tiny | ViT-Base |
|---|---|---|---|
| Entrada | 224×224×3 | 224×224×3 | 224×224×3 |
| Preentrenamiento | ImageNet | ImageNet | ImageNet |
| Optimizador | AdamW | AdamW | AdamW |
| LR fase 1 (cabeza) | 1e-3 | 1e-3 | 1e-3 |
| LR fase 2 (backbone / cabeza) | 1e-5 / 1e-4 | 1e-5 / 1e-4 | 1e-5 / 1e-4 |
| Weight decay | 0.05 | 0.05 | 0.05 |
| Scheduler | CosineAnnealingLR | CosineAnnealingLR | CosineAnnealingLR |
| Épocas fase 1 / fase 2 | 3 / 25 | 3 / 25 | 3 / 25 |
| Batch size | 32 | 32 | 16 |
| Early stopping | paciencia 5 (F1 macro) | paciencia 5 (F1 macro) | paciencia 5 (F1 macro) |
| Semilla | 42 | 42 | 42 |

Los valores exactos viven en los archivos `config_*.json`.

### Aumento de datos (entrenamiento)

- Resize del lado corto a 256 px.
- Random crop 224×224.
- Volteo horizontal (p = 0.5).
- ColorJitter: brillo/contraste/saturación 0.1, tono 0.05.
- Normalización ImageNet: μ = (0.485, 0.456, 0.406), σ = (0.229, 0.224, 0.225).

En validación, prueba y robustez se usa center crop y no se aplica aumento.

---

## Metodología

- **Entrenamiento en dos fases.** Fase 1: backbone congelado, solo la cabeza
  (3 épocas, lr 1e-3). Fase 2: fine-tuning completo con lr diferencial y cosine
  annealing, monitoreando F1 macro de validación.
- **Pérdida.** Entropía cruzada, sin pesos de clase.
- **Selección del modelo.** Mejor F1 macro de validación; parada temprana con
  paciencia de 5 épocas.
- **Métricas.** Exactitud, sensibilidad, especificidad, precisión, F1 macro,
  F1/precisión/recall de la clase positiva y AUC-ROC, derivadas de la matriz de
  confusión. La clase positiva es `si` (lesión).
- **Robustez.** Evaluación de las 226 imágenes de prueba bajo cinco condiciones
  de captura simuladas.

Las fórmulas y la justificación clínica de cada métrica están en `docs/main.pdf`.

---

## Robustez

| Distorsión | Descripción |
|---|---|
| `1_limpio` | Imagen original de prueba |
| `2_ruido_moderado_12dB` | Ruido aditivo con SNR de 12 dB |
| `3_desenfoque_foco` | Desenfoque de foco |
| `4_reflejo_flash` | Reflejo especular por flash |
| `5_angulo_rotacion` | Rotación de ángulo |

Los resultados se reportan con las mismas métricas que el test limpio y se
resumen en `results/<modelo>/robustness.{json,csv}`.

---

## Reproducibilidad

- **Semilla global:** 42.
- **Hardware de referencia:** NVIDIA RTX 3060 Laptop (6 GB), CUDA 12.4.
- **Checkpoints:** `models/efficientnet_b0_best.pt`, `models/vit_tiny_best.pt`,
  `models/vit_base_best.pt`.
- **Resultados:** `results/efficientnet_b0/`, `results/vit_tiny/`,
  `results/vit_base/`.
- **Datos:** no versionados. Para reproducir:

  1. Descarga el conjunto desde Kaggle y construye `dataset.db` con la tabla
     `imagenes` y los splits descritos arriba.
  2. Coloca `test_robustez.db` con la tabla `test_aumentado`.
  3. Ejecuta entrenamiento, evaluación y benchmark con los comandos de [Uso](#uso).

  Alternativamente, solicita las bases y checkpoints a los autores.

---

## Documentación

| Documento | Contenido |
|---|---|
| `docs/main.pdf` | Entrega final: EfficientNet-B0 vs ViT-Tiny, robustez, eficiencia y discusión |
| `docs/informe_vit_base.pdf` | Informe técnico complementario: ViT-Tiny frente a ViT-Base |
| `docs/referencias.bib` | Bibliografía en APA 7 (`biblatex`/`biber`) |
| `MODEL_CARD.md` | Ficha de modelo: uso previsto, datos, métricas y limitaciones |

---

## Limitaciones

- Conjunto pequeño (797 imágenes de entrenamiento): riesgo de sobreajuste y alta
  varianza en las estimaciones.
- La base no incluye identificador de paciente; la división es a nivel de imagen
  y no se puede garantizar separación estricta por paciente.
- Resoluciones heterogéneas y artefactos de captura; el resize puede eliminar
  detalle fino relevante.
- Robustez validada solo para las cinco distorsiones simuladas, no para
  condiciones reales de adquisición.
- Ausencia de validación clínica externa o multicéntrica.
- El proyecto no reemplaza el juicio de un especialista.

---

## Trabajo futuro

- Validación externa con conjuntos multicéntricos y separación por paciente.
- Mapas de atención/saliencia y galerías de errores para interpretabilidad.
- Calibración de probabilidades y análisis de umbral según costo clínico.
- Distorsiones adicionales y evaluación de dominio real.
- Exportación a ONNX/TorchScript y despliegue con inferencia en el borde.

---

## Autores

- **Maximiliano Mateo Carvajal** — `maximiliano.mateo@alumno.uvm.cl`
- **Marcelo Guzmán** — `marcelo.guzman@alumno.uvm.cl`

Proyecto desarrollado para **Proyecto Inteligencia Artificial**, Universidad Viña
del Mar, Escuela de Ingeniería y Negocios, 2026.

---

## Citación

```bibtex
@misc{cancer_oral_cnn_vit_2026,
  title  = {Detección de cáncer oral: EfficientNet-B0 vs ViT-Tiny},
  author = {Carvajal, Maximiliano Mateo and Guzmán, Marcelo},
  year   = {2026},
  url    = {https://github.com/maximateo03/proyecto-ia-cancer-oral}
}
```

---

## Licencia

Uso académico y de investigación. El conjunto de datos conserva la licencia de su
fuente original en Kaggle. Consulta a los autores antes de cualquier uso clínico o
comercial.
