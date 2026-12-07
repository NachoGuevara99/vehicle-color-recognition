# Final pipeline (12-color taxonomy)

Every number in the main README comes from these notebooks. They run in order on
Google Colab and write their outputs to `MyDrive/Proyecto_final/resultados2/` on Drive.

They build on artifacts from the development notebooks in [`../notebooks/`](../notebooks/):
the data index, the `src/` modules, the YOLO detections, the backbone features and
the hand-annotated DETRAC crops. See the main README for the full rebuild order.

| # | Notebook | What it does | GPU |
|---|---|---|---|
| 01 | `01_taxonomia_v2` | Maps VeRi-776 and VCoR labels onto the 12-color taxonomy, adds `pink` and `purple` (deduplicated by MD5) and converts the DETRAC annotations | no |
| 02 | `02_red_propia_C2_H2` | Trains the custom CNN twice: with 7 input channels (C2) and with RGB only (H2). 80 epochs each, resumable. Evaluates on VeRi `c014` and VCoR test | T4, ~2 h |
| 03 | `03_dinov2_clip_v2` | Extracts frozen DINOv2 (ViT-B/14) and CLIP (ViT-B/16) features, then trains linear and MLP heads with a learning-rate sweep, chosen on validation | T4 for the features |
| 04 | `04_evaluacion_detrac_v2` | Runs the four models on the 697 hand-annotated DETRAC vehicles, day and night, with pre-registered McNemar tests against the previous taxonomy | no |
| 05 | `05_video_color` | Video → YOLOv8m + ByteTrack → quality filter → color per vehicle. Writes the annotated video and an attention video | T4 |
| 06 | `06_matrices_confusion_finales` | The 24 final confusion matrices (4 models × 6 test sets) and the accuracy / macro-F1 summary. Checks that it reproduces the numbers of 02–04 | no |
| 07 | `07_imagenes_presentacion` | Gathers the figures and tables used in the presentation | no |

Model names used in the notebooks and tables:

| Name | Model |
|---|---|
| C, C2 | Custom CNN, 7 input channels (R, G, B, S·sin H, S·cos H, S, V) |
| H, H2 | Same network, R, G, B only |
| DINOv2 + mlp / lineal | Frozen DINOv2 ViT-B/14 with an MLP or linear head |
| CLIP + mlp / lineal | Frozen CLIP ViT-B/16 with an MLP or linear head |

The "2" marks the 12-color version; without it, the 10-color version from `notebooks/`.

The notebooks are written in Spanish. Each one opens with a cell explaining what it
does, what it reads and what it writes.
