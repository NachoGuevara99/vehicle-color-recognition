# Vehicle Color Recognition in Traffic Video

Detect the vehicles in a traffic video, follow each one across frames and give it a
single color label. The project also measures how much a color classifier trained on
web photos loses when it is used on real surveillance cameras.

Final project for the course *Aprendizaje Profundo con Aplicación a Visión Artificial*
(Deep Learning with Applications to Computer Vision), Instituto Balseiro, 2026.
Author: Ignacio Guevara.

![Ground-truth boxes (green) and YOLOv8m detections (red, dashed) on a UA-DETRAC test frame](assets/detection_detrac.jpg)
<sub>UA-DETRAC test frame. Green: ground-truth boxes. Red, dashed: YOLOv8m detections at the chosen confidence threshold. Darkened areas are the dataset's ignored regions.</sub>

## Highlights

- **End-to-end pipeline in PyTorch:** YOLOv8m detection, ByteTrack tracking and a
  color classifier. Each tracked vehicle gets one color, and the output is an
  annotated video.
- **Detection without retraining:** YOLOv8m pretrained on COCO reaches
  **AP 0.912** (IoU 0.5) on the UA-DETRAC test set. It finds 95% of the vehicles
  larger than 96 px, which are the ones large enough to classify by color.
- **A small CNN trained from scratch matches large pretrained models:** a custom
  CNN with spatial attention (**323k parameters**) reaches **0.92 accuracy** on
  12 colors (VeRi-776 + VCoR, 59k images). That is on par with frozen **DINOv2**
  and **CLIP** ViT-B backbones (about 86M parameters) with trained heads.
- **Domain shift, measured:** a model trained only on web photos loses
  **48.8% of its macro-F1** on surveillance cameras.
- **Real video, hand-annotated:** on 697 UA-DETRAC vehicles labeled by hand, the
  custom CNN is the best model by day (**0.74**). At night, under yellow street
  lighting, it falls to 0.33 while DINOv2 keeps **0.62**.

## Pipeline

```mermaid
flowchart LR
    A[Video frame] --> B["YOLOv8m<br/>car, bus, truck"]
    B --> C["ByteTrack<br/>one ID per vehicle"]
    C --> D["Quality filter<br/>size, borders, overlap"]
    D --> E["Crop, 64×64"]
    E --> F[Color classifier]
    F --> G["Average over frames<br/>one color per vehicle"]
    G --> H[Annotated video]
```

A crop is only classified if the box is large enough, away from the frame border,
not overlapping another vehicle and above the detector's confidence threshold. The
color of a vehicle is the average of the classifier's probabilities over all the
frames where its crop passes that filter. A second video shows the
classifier's attention map on each vehicle.

## The color classifier

The custom network is built around one idea: color is a low-level, global property of
the vehicle, so the network should be small and should learn where to look.

| Component | Design | Why |
|---|---|---|
| Input | 64×64 crop with 7 channels: R, G, B, S·sin(H), S·cos(H), S, V | Hue is circular, so it is encoded as an angle. It is weighted by saturation so that it fades out for grays, whites and blacks. |
| Backbone | 3 convolutional blocks (32, 64, 128 channels; two 3×3 convolutions + BatchNorm + ReLU each, then max-pooling) | Color does not need depth or high resolution. |
| Spatial attention | 1×1 convolution, sigmoid, normalized to sum 1 over the 8×8 map | Lets the network ignore asphalt, windows, tires and shadows. The map can be visualized. |
| Pooling | Attention-weighted mean and standard deviation of the features (256-d) | The standard deviation separates flat paint from strong reflections. |
| Head | 256 → 128 → 12, dropout 0.3 | |

Training: AdamW, cosine schedule, 80 epochs, batch 128, on a Colab T4 (about one hour).

![The 7 input channels for a red car](assets/input_7_channels.jpg)
<sub>The 7 input channels for a red car (top left: original image).</sub>

**Ablation.** H is the same network fed only the R, G and B channels. A
pre-registered McNemar test (10-color version, notebook 19) found **no detectable
difference** from the 7-channel model, and with 12 colors the RGB-only H2 scores at
least as well (table below). The extra HSV channels did not prove their worth, so
the simpler model is the one to keep.

## Data

| Dataset | What it is | Role here |
|---|---|---|
| [VeRi-776](https://vehiclereid.github.io/VeRi/) | 49k images of 776 vehicles seen by 20 surveillance cameras | Training and test. Camera `c014` is held out as the test set (3,568 images). |
| [VCoR](https://www.kaggle.com/datasets/landrykezebou/vcor-vehicle-color-recognition-dataset) | 10k web photos of vehicles, labeled by color | Training and test (official split, 1,510 test images) |
| [UA-DETRAC](https://arxiv.org/abs/1511.04136) | Traffic video from road cameras, with vehicle boxes (the original site is offline; the dataset is mirrored on Kaggle) | Detector evaluation (40 test sequences). 697 vehicles hand-annotated with their color: 448 by day, 249 at night. |

The two training sets disagree on color names, so they are mapped onto one
**12-color taxonomy**: white, gray, black, red, blue, green, yellow, orange, beige,
brown, pink, purple. For example, `grey` and `silver` become `gray`, `golden` and
`tan` become `beige`, and VCoR's `gold` is dropped because it mixes copper,
champagne and rose gold. Duplicate images across splits were detected by hash and
removed.

The datasets are **not included** in this repository; their licenses do not allow
redistribution. The figures in `assets/` show a few frames for illustration only.

![The same vehicle seen by four VeRi-776 cameras](assets/same_vehicle_4_cameras.jpg)
<sub>The same vehicle in four VeRi-776 cameras. The color label is the same; the pixels are not.</sub>

## Results

### Color accuracy by domain

The four final models, all with the 12-color taxonomy. VeRi and VCoR are curated
image datasets. DETRAC is real traffic video, annotated by hand.

| Model | Trained parameters | VeRi `c014` | VCoR test | DETRAC, all (697) | DETRAC, day (448) | DETRAC, night (249) |
|---|---|---|---|---|---|---|
| Custom CNN, 7 channels (C2) | 323k | 0.923 | 0.910 | 0.560 | 0.734 | 0.245 |
| Custom CNN, RGB only (H2) | 322k | 0.927 | 0.915 | 0.593 | **0.741** | 0.325 |
| DINOv2 ViT-B/14, frozen + MLP head | head only | **0.936** | 0.868 | **0.659** | 0.681 | **0.618** |
| CLIP ViT-B/16, frozen + MLP head | head only | 0.920 | 0.905 | 0.491 | 0.563 | 0.361 |

Accuracy. Macro-F1, per-class scores and all confusion matrices are in
[`results/tables/`](results/tables/).

### Domain transfer

The same custom CNN, trained on one domain or both, and tested on each (10-color
taxonomy, macro-F1):

| Trained on | VeRi `c014` (surveillance) | VCoR test (web photos) |
|---|---|---|
| VCoR (web photos) | **0.471** | 0.921 |
| VeRi (surveillance) | 0.915 | **0.600** |
| Both | 0.931 | 0.914 |

- Web photos to surveillance costs **48.8%** of macro-F1. Surveillance to web photos
  costs 34.4%; that one is an upper bound, because VeRi's test camera shares vehicles
  with its training cameras.
- This was predicted before training. In CIELAB color space, moving from one dataset
  to the other shifts a class by 19.3 units, while neighboring classes are only 14.5
  units apart. Changing domain moves a car further than changing its color.
- Training on both domains costs nothing in either one.

### Detection (YOLOv8m, COCO weights, UA-DETRAC test)

| AP at IoU 0.5 | AP at IoU 0.7 | Precision | Recall | Recall, vehicles > 96 px |
|---|---|---|---|---|
| 0.912 | 0.854 | 0.927 | 0.830 | 0.954 |

Precision and recall are at confidence ≥ 0.413, the threshold with the best F1 on the
*train* split.

### What the confusion matrices show

- **Night shifts colors toward warm tones.** Under yellow street lighting the custom
  CNNs read white as beige or yellow and black as brown. CLIP has the same problem.
  DINOv2 barely does: it gets 53 of 64 white cars right at night.
- **Pretrained backbones look at shape.** DINOv2 and CLIP call 13 of 14 yellow
  vehicles `blue`. In VeRi, most blue vehicles are buses, so the backbones learned
  "bus" rather than "blue". The network trained from scratch looks more at the color.
- A day/night hybrid (H2 by day, DINOv2 at night) would reach about 0.70 on the 697
  vehicles. It is not reported as a result, because it was chosen by looking at this
  test set. It would need an automatic day/night switch and fresh data.

### Method

- The main comparisons were pre-registered: the hypothesis and the test were written
  down before training, then checked with exact McNemar tests, with Bonferroni
  correction when there were several.
- Accuracies on the hand-annotated set come with 95% confidence intervals.
- The VeRi test camera is never seen in training (leave-one-camera-out).

## Repository layout

```
├── notebooks_v2/     final pipeline, 12-color taxonomy: every number above comes from here
├── notebooks/        development: data exploration, splits, architecture, first training
│                     runs, ablations, detection and annotation (10-color taxonomy)
├── docs/             design documents: metrics, datasets, architecture, notebook guide
├── results/tables/   results as CSV: accuracy, macro-F1, confusion matrices, training curves
├── assets/           figures used in this README
└── presentation/     final presentation (PDF, Spanish)
```

## How to run

The notebooks run on **Google Colab with a T4 GPU**, with the data on Google Drive.

1. Download the datasets (links above) and place their zip files in
   `MyDrive/Proyecto_final/Datasets/`.
2. Open the notebooks in Colab. Each one mounts Drive and reads and writes under
   `MyDrive/Proyecto_final/`. Colab already has PyTorch, scikit-learn, pandas and
   OpenCV; the notebooks install `ultralytics`, `lap` and `open_clip_torch` when they
   need them.
3. Run them in order. The final notebooks reuse what the development ones produce
   (data index and splits, the `src/` modules, YOLO detections, backbone features and
   the hand-annotated crops) and compare against their models. A full rebuild runs
   `notebooks/` 01–05, 09, 11–13, 15, 16, 18 and 19, then `notebooks_v2/` 01–06.
   See [`notebooks_v2/README.md`](notebooks_v2/README.md) and
   [`docs/03_notebooks.md`](docs/03_notebooks.md) for what each step reads and writes.

The notebooks and design documents are written in **Spanish**. Each notebook opens
with a cell explaining what it does, what it reads and what it writes.

## Limitations

- One training seed per model. Differences of one or two points may be noise.
- The 697 DETRAC vehicles were annotated by one person. Some classes have only one to
  five examples (orange, beige, blue at night), so per-class scores there are not
  reliable. The annotation has no pink or purple.
- VeRi's test camera holds the same vehicles as its training cameras (seen from a
  different angle), so in-domain VeRi scores are optimistic.
- The original plan also included counting vehicles at an intersection and a ResNet18
  baseline. Neither was done.

## Credits

Datasets: VeRi-776 (Liu et al.), VCoR (Panetta et al.), UA-DETRAC (Wen et al.).
Models: YOLOv8 and its ByteTrack integration (Ultralytics), DINOv2 (Meta AI), CLIP
(OpenAI, through `open_clip`).
