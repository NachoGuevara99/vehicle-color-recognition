# Results

CSV tables produced by the notebooks. Column names are in Spanish (`modelo` = model,
`conjunto` / `test` = test set, `clase` = class, `acc` = accuracy, `epoca` = epoch,
`perdida` = loss).

## Test sets

| Name | What it is | n |
|---|---|---|
| `veri`, `veri_c014` | VeRi-776, camera `c014`, held out of training | 3,568 images |
| `vcor`, `vcor_test` | VCoR official test split | 1,510 images |
| `veri_vcor` | Both together | 5,078 images |
| `detrac_dia`, `detrac_noche`, `detrac_total` | UA-DETRAC vehicles labeled by hand: day, night, all | 448, 249, 697 vehicles |
| `397 originales`, `300 limpios` | The two DETRAC annotation rounds: the first includes taxis and buses, the second does not | 397, 300 |

## Where to look

| File | Contents |
|---|---|
| `tables/matrices_finales_resumen.csv` | **Main table:** accuracy and macro-F1 of the four final models on every test set |
| `tables/matrices_finales_por_clase.csv` | F1, precision and recall per class for the same |
| `tables/matriz_final_<model>_<set>.csv` | The 24 final confusion matrices. Rows: true color. Columns: predicted color |
| `tables/detrac_accuracy.csv` | DETRAC accuracy with 95% confidence intervals, per sample, day/night and taxonomy version |
| `tables/detrac_contra_C2.csv` | Each model against the 7-channel CNN on DETRAC: discordant pairs and McNemar p-values |
| `tables/*_v1_contra_v2.csv` | 10-color against 12-color versions of each model, with McNemar tests |
| `tables/red_propia_*.csv` | The custom CNN (C2, H2) on VeRi and VCoR |
| `tables/backbones_*.csv`, `cabezas_*.csv` | DINOv2 and CLIP: head comparison, learning-rate sweep, chosen heads |
| `tables/historia_*.csv` | Training curves of C2 and H2: loss, accuracy and validation F1 per epoch |
| `tables/confusion_*.csv` | Intermediate confusion matrices, per model and per DETRAC sample |

In file names, `DINOv22` and `CLIP2` are the 12-color versions of DINOv2 and CLIP.
