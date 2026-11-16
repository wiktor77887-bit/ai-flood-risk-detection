# AI Flood Risk Detection from LiDAR Surface Models

A U-Net detects buildings in airborne LiDAR surface models, and a flood simulation shows which of them go under water as a river rises. Everything runs from elevation data alone: no building database is needed, so the same pipeline works for any area with a LiDAR surface model, in Poland or abroad.

<p align="center"><img src="docs/flood_wroclaw.gif" alt="Flood simulation for the Odra river in Wrocław" width="560"></p>

Engineering thesis at Poznań University of Technology (2026, team project).

> **Status:** this repository presents the method and results. The source code and trained model will be published together with the accompanying journal paper, which is in preparation.

## How it works

```mermaid
flowchart LR
    A["LiDAR surface model<br/>(DSM, 0.5 m)"] --> B["U-Net<br/>building segmentation"]
    A --> C["Ground estimate<br/>(DSM without buildings<br/>and vegetation)"]
    B --> D["Flood simulation<br/>water level +0.1 m steps"]
    C --> D
    D --> E["Flooded buildings<br/>by water depth"]
    D --> F["Animated map<br/>(GIF) + web app"]
```

1. **Input.** A digital surface model (DSM) from airborne LiDAR at 0.5 m per pixel: the height of roofs, trees and ground. For Poland it comes from the national geoportal (NMPT).
2. **Building segmentation.** A U-Net with a ResNet34 encoder takes the DSM as a single-channel image and outputs a building probability for every pixel.
3. **Ground estimate.** Buildings and vegetation are removed from the DSM to approximate the bare ground the water flows over.
4. **Flood simulation.** Starting from the river's normal level, the water rises in 10 cm steps. At each step, every area below the water level that is connected to the river is flooded (flood-fill from the river channel).
5. **Impact.** For each step the pipeline counts the flooded area and the flooded buildings, split by water depth at the building: below 0.5 m, 0.5–1.5 m, and 1.5 m or more. The result is a table and an animated map.

## Building segmentation

<p align="center"><img src="docs/segmentation_example.png" alt="DSM input, U-Net probability and detected buildings" width="820"></p>

| | |
|---|---|
| Labels | official building footprints (BDOT10k) rasterised onto the DSM grid |
| Tiles | 256 × 256 px (128 × 128 m), heights normalised with the city's 2nd–98th percentiles |
| Training cities | Poznań, Bydgoszcz, Wrocław |
| Validation city | Warszawa, held out completely |
| Model | U-Net, ResNet34 encoder pretrained on ImageNet (`segmentation_models_pytorch`), 1 input channel |
| Loss | binary cross-entropy + Dice |
| Optimiser | Adam, learning rate 3·10⁻⁴ with warm-up and cosine decay |
| Augmentation | flips and rotations |
| Training | 95 epochs, about 125 hours, GPU with mixed precision |

Splitting by city rather than by random tiles avoids leakage: neighbouring tiles of the same district look almost identical, so a random split would inflate the score. Validating on a city the model never saw tests whether it learned the shape of buildings or just the layout of the training cities.

| City | Role | IoU | Dice |
|---|---|---|---|
| Poznań | training | ≈ 0.92 | ≈ 0.96 |
| Warszawa | validation (unseen) | ≈ 0.78 | ≈ 0.88 |

The gap of about 14 points is the cost of moving to a new city. It is not classic overfitting: the validation loss flattens at about 0.29 instead of rising.

<p align="center"><img src="docs/training_curves.png" alt="Training and validation loss and IoU" width="820"></p>

## Flood simulation results

The key question is whether buildings found by the model are good enough for flood analysis. To check it, we ran the same simulation twice for each city: once with the buildings detected by the U-Net and once with the official footprints.

<p align="center"><img src="docs/exposure_model_vs_bdot.png" alt="Flooded buildings: U-Net mask vs official footprints, four cities" width="820"></p>

The two curves almost overlap. Over the whole range from 0 to 8 m of water rise, the share of flooded buildings differs on average by:

| City | Mean difference | Largest difference |
|---|---|---|
| Poznań | 0.3 pp | 1.3 pp |
| Wrocław | 0.3 pp | 2.8 pp |
| Warszawa (held out) | 0.5 pp | 1.1 pp |
| Bydgoszcz | 0.9 pp | 2.2 pp |

pp = percentage points. The curves also show where each city is vulnerable: in the Wrocław frame most buildings flood between +5.5 and +6 m, in Poznań the jump comes at about +7 m.

<p align="center"><img src="docs/flood_poznan.gif" alt="Flood simulation for the Warta river in Poznań" width="560"></p>

### Ground estimated from the DSM vs the official terrain model

The simulation needs bare ground, but a DSM contains roofs and trees. We compared the estimated ground with the official digital terrain model (NMT) on 1 km frames in Wrocław and Bydgoszcz:

- On open terrain the estimate is close: mean absolute error 0.17 m in Wrocław.
- Under vegetation it is much worse: 1.8 m in Wrocław and 5.3 m in Bydgoszcz.
- Even so, the flooded-building counts barely change: on average about 1 percentage point between the two terrain sources. The flooded area differs more (water-extent IoU about 0.7), because the errors sit mostly in parks and green areas.

### Other countries

The model was trained only on Polish cities. We also ran it on public LiDAR surface models from England (York), the Netherlands (Maastricht) and Switzerland (Basel), which the app reads directly from national map services.

<p align="center"><img src="docs/flood_york.gif" alt="Flood simulation for the Ouse river in York" width="480"></p>

It finds the larger buildings well but misses many of the small, tightly packed houses in York's historic centre, so results abroad need checking city by city.

## Web app

A Streamlit app runs the whole pipeline on a server: you either upload your own surface model (`.tif`) or pick a place on a map, and the app finds the river, detects the buildings and generates the flood animation. Large files are read in windows, so only the chosen area is loaded into memory.

## Limitations

- The flood model is static: water fills everything below a given level that is connected to the river. It does not model flow, time, embankments that fail, or drainage.
- The ground estimate is weakest under dense vegetation.
- Results abroad depend on how similar the city's buildings are to the Polish training cities.
- For the training cities, the simulated frames can overlap areas the model was trained on. Warszawa is the fully independent test.

## Tech stack

Python · PyTorch · segmentation_models_pytorch · Rasterio / GDAL · GeoPandas · NumPy · Matplotlib · Streamlit · QGIS

## Data sources

- Poland: NMPT (surface model), NMT (terrain model) and BDOT10k building footprints, © Główny Urząd Geodezji i Kartografii, [geoportal.gov.pl](https://www.geoportal.gov.pl)
- England: Environment Agency LIDAR Composite DSM 1 m, © Crown copyright, Open Government Licence v3.0
- Netherlands: AHN, via PDOK
- Switzerland: swissSURFACE3D Raster, © swisstopo
