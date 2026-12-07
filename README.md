# Clasificación de cáncer oral: EfficientNet-B0 vs ViT-Tiny

Este repositorio compara una red neuronal convolucional (EfficientNet-B0) y un
Vision Transformer compacto (ViT-Tiny) en la clasificación binaria de imágenes
clínicas de la cavidad oral. La clase positiva (`si`) corresponde a lesión y la
clase negativa (`no`) a tejido sano. Se incluye además ViT-Base como referencia
interna del repositorio.

El proyecto tiene fines académicos. Los modelos son herramientas de apoyo y no
sustituyen el diagnóstico de un profesional de la salud.

## Pregunta de investigación e hipótesis

**Pregunta.** ¿Existen casos en los que EfficientNet-B0 supere a ViT-Tiny al
clasificar imágenes de cáncer oral?

**Hipótesis.** ViT-Tiny obtiene un mejor desempeño gracias a su modelado
contextual de la forma y la estructura de la imagen. La comparación se realiza
con exactitud, sensibilidad, especificidad, precisión, F1 macro y AUC-ROC.

## Estado del proyecto

| Componente | Estado |
|---|---|
| ViT-Tiny | Implementado y evaluado |
| ViT-Base | Implementado y evaluado como referencia interna |
| EfficientNet-B0 | Pipeline en implementación; resultados pendientes |
| Evaluación de robustez | Implementada |
| Benchmark de eficiencia | Implementado para ViT-Tiny |

Los valores de EfficientNet-B0 se incorporarán a las tablas cuando finalice su
entrenamiento. La documentación conserva la arquitectura y la configuración
previstas, pero no reporta métricas hasta que existan los artefactos en
`results/efficientnet_b0/`.

## Metodología

Los modelos se inicializan con pesos preentrenados en ImageNet y se ajustan en
dos fases: tres épocas con el backbone congelado y hasta 25 épocas de ajuste fino
con AdamW, tasas de aprendizaje diferenciadas y planificador coseno. Se monitoriza
el F1 macro de validación y se aplica parada temprana con paciencia de cinco
épocas. El preprocesamiento redimensiona el lado corto a 256 píxeles, recorta a
224×224 y normaliza con la media y desviación de ImageNet; el entrenamiento añade
volteo horizontal y `ColorJitter`.

La evaluación reporta exactitud, sensibilidad, especificidad, precisión, F1 macro
y AUC-ROC. Se adopta la clase `si` como positiva porque el costo clínico de un
falso negativo es mayor que el de un falso positivo.

## Resultados

### Conjunto de prueba limpio (n = 226)

| Métrica | EfficientNet-B0 | ViT-Tiny | ViT-Base |
|---|---:|---:|---:|
| Parámetros | 4.0 M | 5.5 M | 85.8 M |
| Exactitud | — | 0.9292 | 0.9513 |
| F1 macro | — | 0.9291 | 0.9509 |
| Sensibilidad (`si`) | — | 0.9244 | 0.9916 |
| Especificidad (`no`) | — | 0.9346 | 0.9065 |
| Precisión (`si`) | — | 0.9402 | 0.9219 |
| AUC-ROC | — | 0.9800 | 0.9927 |
| Mejor F1 de validación | — | 0.9375 | 0.9551 |

### Robustez (exactitud por distorsión)

| Distorsión | EfficientNet-B0 | ViT-Tiny | ViT-Base |
|---|---:|---:|---:|
| Limpio | — | 0.9204 | 0.9381 |
| Ruido moderado (12 dB SNR) | — | 0.9071 | 0.9336 |
| Desenfoque de foco | — | 0.9027 | 0.9425 |
| Reflejo de flash | — | 0.9248 | 0.9336 |
| Rotación de ángulo | — | 0.9381 | 0.9336 |

### Eficiencia computacional

| Indicador | EfficientNet-B0 | ViT-Tiny | ViT-Base |
|---|---:|---:|---:|
| Parámetros totales | 4 010 110 | 5 524 802 | 85 800 194 |
| Tamaño del checkpoint | — | 21.13 MB | 327.3 MB |
| Latencia, lote 1 | — | 14.507 ms/img | — |
| Latencia, lote 32 | — | 9.470 ms/img | — |
| Throughput, lote 32 | — | ~105.6 img/s | — |

Las mediciones corresponden a una NVIDIA RTX 3060 Laptop (6 GB) con CUDA 12.4.
La latencia incluye carga, decodificación y preprocesamiento de la imagen, por lo
que representa el costo extremo a extremo y no solo el tiempo de inferencia.

## Datos

El conjunto de origen es
[Oral Cancer Images for Classification](https://www.kaggle.com/datasets/muhammadatef/oral-cancer-images-for-classification).

| Subconjunto | Clase `no` | Clase `si` | Total |
|---|---:|---:|---:|
| Entrenamiento | 378 | 419 | 797 |
| Validación | 53 | 59 | 112 |
| Prueba | 107 | 119 | 226 |
| **Total** | **538** | **597** | **1 135** |

Las imágenes presentan resoluciones heterogéneas (desde 90×89 hasta
9 248×6 936 píxeles) y formatos JPEG, PNG, JFIF y WebP. La base no incluye un
identificador de paciente, por lo que la división es a nivel de imagen.

### Bases SQLite

`dataset.db` contiene la tabla `imagenes` con `id`, `etiqueta` (`si`/`no`),
`label_num` (`1`/`0`), `conjunto` (`train`/`val`/`test`), `nombre_archivo` y
`datos_blob`. `test_robustez.db` contiene la tabla `test_aumentado` con `id`,
`id_original`, `tipo_distorsion`, `etiqueta`, `label_num`, `nombre_archivo` y
`datos_blob`.

Las cinco condiciones son `1_limpio`, `2_ruido_moderado_12dB`,
`3_desenfoque_foco`, `4_reflejo_flash` y `5_angulo_rotacion`.

## Estructura del repositorio

```text
.
├── src/                  # pipeline (ver src/README.md)
├── notebooks/            # análisis exploratorio
├── models/               # checkpoints (no versionados)
├── results/              # métricas e historiales
├── docs/                 # informe, figuras y referencias
├── data/split_manifest.csv
├── config_base.json
├── config_tiny.json
├── requirements.txt
├── CONFIGS.md
└── README.md
```

La explicación detallada de cada módulo está en [`src/README.md`](src/README.md)
y la de los hiperparámetros en [`CONFIGS.md`](CONFIGS.md).

## Instalación

### Requisitos

Se requiere Python 3.11. El entorno de referencia utiliza PyTorch 2.6.0,
torchvision 0.21.0 y timm 1.0.31 sobre una GPU NVIDIA RTX 3060 de 6 GB con
CUDA 12.4. El proyecto también funciona en CPU, aunque el entrenamiento es
considerablemente más lento.

### Procedimiento

1. Clonar el repositorio y acceder a su directorio:

   ```bash
   git clone https://github.com/maximateo03/proyecto-ia-cancer-oral.git
   cd proyecto-ia-cancer-oral
   ```

2. Crear y activar un entorno virtual:

   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Linux / macOS
   source venv/bin/activate
   ```

3. Instalar PyTorch antes que el resto de dependencias, para evitar que pip
   instale la versión CPU por defecto:

   ```bash
   # GPU con CUDA 12.4
   pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
   # CPU
   pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
   ```

4. Instalar las dependencias restantes:

   ```bash
   pip install -r requirements.txt
   ```

5. Verificar la instalación:

   ```bash
   python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   python -c "import timm, sklearn, matplotlib, pandas, PIL; print('OK')"
   ```

6. Colocar `dataset.db`, `test_robustez.db` y los checkpoints según la sección
   [Reproducibilidad](#reproducibilidad).

Si `torch.cuda.is_available()` devuelve `False` en un equipo con GPU, reinstalar
la rueda CUDA con `--force-reinstall`. En Windows, si la activación del entorno
está bloqueada, ejecutar `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

## Uso

Los comandos se ejecutan desde la raíz del repositorio.

### Entrenamiento

```bash
python src/train.py --config config_tiny.json
python src/train.py --config config_base.json
```

El mejor checkpoint se guarda en `models/` y el historial en
`results/<modelo>/train_history.json`. Cuando finalice la implementación de
EfficientNet-B0 se añadirá `config_efficientnet.json` y el comando será análogo.

### Evaluación

```bash
python src/evaluate.py --config config_tiny.json
python src/evaluate.py --config config_base.json
```

Genera `test_metrics.json`, `robustness.csv` y `robustness.json` en
`results/<modelo>/`.

### Benchmark

```bash
python src/benchmark.py
```

Actualmente lee `config_tiny.json`; la opción `--config` se incorporará junto con
EfficientNet-B0.

### Figuras y documento

```bash
python src/make_figures.py
python src/make_figures_tiny.py
jupyter lab notebooks/
```

La compilación del informe se realiza desde `docs/` con `pdflatex` y `biber`:

```bash
cd docs
pdflatex -interaction=nonstopmode main.tex
biber main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

## Reproducibilidad

### Artefactos

Las bases de datos y los checkpoints superan el límite de 100 MB por archivo de
Git, por lo que se distribuyen como archivos adjuntos de la
[release `v1.0.0`](https://github.com/maximateo03/proyecto-ia-cancer-oral/releases/tag/v1.0.0):

| Artefacto | Tamaño | Función |
|---|---:|---|
| [`dataset.db`](https://github.com/maximateo03/proyecto-ia-cancer-oral/releases/download/v1.0.0/dataset.db) | 177 MB | Imágenes y splits train/val/test |
| [`test_robustez.db`](https://github.com/maximateo03/proyecto-ia-cancer-oral/releases/download/v1.0.0/test_robustez.db) | 78 MB | 226 imágenes × 5 distorsiones |
| [`vit_tiny_best.pt`](https://github.com/maximateo03/proyecto-ia-cancer-oral/releases/download/v1.0.0/vit_tiny_best.pt) | 21 MB | Checkpoint de ViT-Tiny |
| [`vit_base_best.pt`](https://github.com/maximateo03/proyecto-ia-cancer-oral/releases/download/v1.0.0/vit_base_best.pt) | 327 MB | Checkpoint de ViT-Base |
| `efficientnet_b0_best.pt` | ~16 MB | Checkpoint de EfficientNet-B0 (pendiente) |

Descarga completa:

```bash
gh release download v1.0.0 --dir artefactos
```

Los SHA-256 de referencia son:

```text
dataset.db                 3B796995EAABBB68B0669C468C9F68BDABF1B15B52C7CBDF6E46089A9AD39A70
test_robustez.db           59664D32044956951D0327ACB2C6B428D3E069669625EC8BBD831B3CCEE98B5B
vit_base_best.pt           27A941FCA3C5CF0BB9D9D37EAF8E7EC64D4674D77C8DE323F57E44C8AF489BE2
vit_tiny_best.pt           D1F14E9EC7E1A942443289CA8F3EDAFFF3A5AFF2BA5E54A1A8B0716980EDE8BD
```

### Ruta A — reproducción exacta

1. Descargar los artefactos y copiarlos a la raíz y a `models/`.
2. Verificar la integridad:

   ```powershell
   Get-FileHash dataset.db,test_robustez.db,models\*.pt -Algorithm SHA256
   ```

3. Reproducir las métricas publicadas:

   ```bash
   python src/evaluate.py --config config_tiny.json
   python src/evaluate.py --config config_base.json
   ```

   Con los mismos checkpoints y las mismas bases, `evaluate.py` es
   determinista: los valores deben coincidir con `results/`.

### Ruta B — reconstrucción desde el conjunto original

El conjunto debe descargarse de Kaggle y organizarse en `data/raw/no/` y
`data/raw/si/`. La división utilizada es estratificada, con semilla 42 y tamaños
exactos de 797, 112 y 226 imágenes.

El repositorio incluye el script de preparación:

```bash
python src/prepare_data.py --raw data/raw --out dataset.db --seed 42
```

El script valida que haya 1 135 imágenes, realiza la división estratificada y
genera `data/split_manifest.csv` con el MD5 de cada imagen.

La división reproduce los tamaños y la proporción de clases, pero no
necesariamente la asignación imagen por imagen. `data/split_manifest.csv`
contiene la asignación de referencia con el MD5 de cada imagen; si no coincide,
debe utilizarse el `dataset.db` de la Ruta A.

`test_robustez.db` es el artefacto que define los resultados de robustez. Su
reconstrucción aproximada requiere aplicar las cinco distorsiones documentadas;
para reproducir exactamente las métricas publicadas debe usarse la base
distribuida.

### Determinismo

`train.py` fija la semilla de Python, NumPy, PyTorch y CUDA con `set_seed(42)`.
No se activa el modo determinista de cuDNN, por lo que el reentrenamiento es
reproducible en distribución pero no necesariamente bit a bit. La evaluación con
checkpoints fijos sí es determinista. Para afirmar diferencias entre
arquitecturas se recomienda reportar media y desviación estándar sobre al menos
tres semillas.

## Documentación

| Documento | Contenido |
|---|---|
| `docs/main.pdf` | Informe final: EfficientNet-B0 vs ViT-Tiny, robustez y eficiencia |
| `docs/informe_vit_base.pdf` | Informe complementario: ViT-Tiny frente a ViT-Base |
| `docs/referencias.bib` | Bibliografía en APA 7 |
| `MODEL_CARD.md` | Ficha de modelo: uso previsto, datos, métricas y limitaciones |
| `src/README.md` | Documentación técnica del pipeline |
| `CONFIGS.md` | Guía de las configuraciones experimentales |

## Limitaciones

- El conjunto es pequeño (797 imágenes de entrenamiento), lo que aumenta el
  riesgo de sobreajuste y la varianza de las estimaciones.
- La base no incluye identificador de paciente; la división es a nivel de imagen.
- La robustez se evalúa solo con cinco distorsiones simuladas.
- No se dispone de validación clínica externa ni multicéntrica.

## Autores y licencia

- **Maximiliano Mateo Carvajal** — `maximiliano.mateo@alumno.uvm.cl`
- **Marcelo Guzmán** — `marcelo.guzman@alumno.uvm.cl`

Proyecto desarrollado para **Proyecto Inteligencia Artificial — Entrega Final**,
Escuela de Ingeniería y Negocios, Universidad Viña del Mar, 2026.

Uso académico y de investigación. El conjunto de datos conserva la licencia de su
fuente original en Kaggle. Los checkpoints y el código pueden reutilizarse con
atribución a los autores.
