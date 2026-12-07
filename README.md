# Clasificación de cáncer oral: EfficientNet-B0 vs ViT-Tiny

Documento final: `docs/main.pdf` (EfficientNet-B0 vs. ViT-Tiny, más la comparación
complementaria con ViT-Base). En `docs/` se conservan únicamente la rúbrica del
proyecto, el main y `informe_vit_base.pdf` (evaluación técnica de ViT-Tiny frente
a ViT-Base), junto con sus figuras y `referencias.bib`. El repositorio mantiene
además el pipeline de los Vision Transformers (`vit_base_patch16_224` y
`vit_tiny_patch16_224`, mediante `timm`) sobre `dataset.db` y `test_robustez.db`.

## Estructura
```
src/
  dataset.py      # lectura SQLite -> PyTorch Dataset
  transforms.py   # resize 224x224 + normalización ImageNet
  model.py        # ViT (timm), arquitectura configurable por config
  train.py        # fase de cabeza congelada + ajuste fino, early stopping
  evaluate.py     # test limpio + robustez
  benchmark.py    # latencia / throughput
  make_figures.py, make_figures_tiny.py  # figuras de los informes
models/           # checkpoints
results/          # métricas, historial y tablas por variante
docs/             # rúbrica, main.tex/pdf, informe_vit_base.tex/pdf, figuras y referencias.bib
config_base.json, config_tiny.json  # hiperparámetros
```

## Instalación
```bash
pip install -r requirements.txt
```
> Nota: el torch instalado aquí es CPU-only. Para GPU (CUDA), instala la rueda
> correspondiente desde https://pytorch.org antes de entrenar.

## Entrenamiento
```bash
# ViT-Base
venv\Scripts\python.exe src/train.py --config config_base.json
# ViT-Tiny
venv\Scripts\python.exe src/train.py --config config_tiny.json
```
(Usar el entorno virtual Python 3.11 con CUDA; el Python 3.14 del sistema es CPU-only.)
Guarda el mejor checkpoint en `models/vit_*_best.pt` y el historial en
`results/vit_*/train_history.json`, según el config utilizado.

## Evaluación
```bash
venv\Scripts\python.exe src/evaluate.py --config config_base.json
venv\Scripts\python.exe src/evaluate.py --config config_tiny.json
```
Genera `results/vit_*/test_metrics.json`, `results/vit_*/robustness.csv` y
`results/vit_*/robustness.json`.

## Datos esperados en el directorio actual
- `dataset.db` (tabla `imagenes`): 1.135 imágenes — 538 tejidos sanos (`no`) y
  597 lesiones (`si`); división: 797 entrenamiento, 112 validación y 226 prueba.
- `test_robustez.db` (tabla `test_aumentado`): 5 distorsiones × 226 imágenes.
- Origen declarado del conjunto:
  https://www.kaggle.com/datasets/muhammadatef/oral-cancer-images-for-classification

## Archivos no versionados
Por el límite de 100 MB por archivo de GitHub, no se suben `dataset.db`,
`test_robustez.db` ni los checkpoints de `models/`. Para reproducir los
experimentos:
1. Coloca `dataset.db` (tabla `imagenes`) y `test_robustez.db` (tabla
   `test_aumentado`) en la raíz del proyecto, según se describe arriba.
2. Entrena con los comandos de esta sección para generar
   `models/vit_base_best.pt` y `models/vit_tiny_best.pt`, o solicita los
   checkpoints a los autores.

## Documentos LaTeX

En `docs/` se conservan solo tres documentos:

- `PROYECTO IA Rúbrica.pdf` — rúbrica del proyecto.
- `main.tex` / `main.pdf` — entrega final (EfficientNet-B0 vs. ViT-Tiny y
  comparación complementaria con ViT-Base).
- `informe_vit_base.tex` / `informe_vit_base.pdf` — informe técnico con la
  evaluación de ViT-Tiny frente a ViT-Base.

Las citas usan APA 7 (`biblatex`) con la bibliografía en `docs/referencias.bib`.
`latexmk` requiere Perl (no instalado aquí), así que se compila manualmente.
Desde `docs/`, para `main` o `informe_vit_base`:
```bash
pdflatex -interaction=nonstopmode archivo.tex
biber archivo
pdflatex -interaction=nonstopmode archivo.tex
pdflatex -interaction=nonstopmode archivo.tex
```
