# Development notebooks (10-color taxonomy)

The project's working history: data exploration, splits, the architecture, the first
training runs, detection, hand annotation and ablations. The final results come from
[`../notebooks_v2/`](../notebooks_v2/), which reuses several of these outputs.

All of them run on Google Colab and read and write under `MyDrive/Proyecto_final/` on
Drive. [`../docs/03_notebooks.md`](../docs/03_notebooks.md) lists, for each one, what it
reads, what it writes and how long it takes.

| # | Notebook | What it does |
|---|---|---|
| 01 | `01_setup_e_inventario` | Creates the folder layout and `configs/base.yaml` (seed, paths, color taxonomy); inventories the dataset zips |
| 02 | `02_veri_exploracion` | Explores VeRi-776 and extracts its labels |
| 03 | `03_vcor_exploracion` | Explores VCoR and checks for leakage: exact duplicates, duplicates across splits, conflicting labels |
| 04 | `04_indice_y_splits` | Builds the unified index and the leave-one-camera-out folds, with assertions that test cameras never reach training |
| 05 | `05_pipeline_y_arquitectura` | The `Dataset`, the 7-channel input and the custom CNN. Writes `src/data.py` and `src/color_cnn.py`, then runs a battery of checks |
| 06 | `06_diagnostico_clases` | **Obsolete**, kept as a record: class diagnosis using HSV hue, which is undefined for grays. Replaced by 07 |
| 07 | `07_diagnostico_cielab` | Class diagnosis in CIELAB; measures the color gap between the two datasets |
| 08 | `08_entrenamiento` | First training run. Superseded by 09 |
| 09 | `09_transferencia_dominios` | **Domain transfer:** trains on web photos, on surveillance images and on both, and tests on each |
| 10 | `10_aicity_inventario` | Inventory of the AI City Challenge data. Closed when vehicle counting left the scope |
| 11 | `11_deteccion_detrac` | YOLOv8m on UA-DETRAC: AP, operating threshold, recall by box size |
| 12 | `12_recortes_color` | Quality filter for crops, and color on the ground-truth DETRAC boxes |
| 13 | `13_anotacion_color` | In-notebook annotation tool; color of 397 DETRAC vehicles labeled by hand; full YOLO → crop → color evaluation |
| 14 | `14_video_color` | First annotated video and attention video |
| 15 | `15_dinov2_color` | Frozen DINOv2 + trained heads, compared with the custom CNN |
| 16 | `16_clip_color` | Frozen CLIP + trained heads, compared with the custom CNN |
| 17 | `17_matrices_confusion` | Confusion matrices for all models |
| 18 | `18_anotacion_detrac_limpia` | Second annotation: 300 DETRAC vehicles (150 day, 150 night) without taxis or buses |
| 19 | `19_ablacion_solo_rgb` | Ablation: the same CNN with RGB input only |
| 20 | `20_galeria_por_color` | Image galleries per label and dataset: the same color name means different things in each one |
| 21 | `21_taxonomia_cielab` | Measured color of each label in CIELAB; the basis for the 12-color taxonomy |

The notebooks are written in Spanish and are stored without outputs.
