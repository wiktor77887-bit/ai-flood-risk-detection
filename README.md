# AI Flood Risk Detection from LiDAR Surface Models

A U-Net detects buildings in airborne LiDAR surface models, and a flood simulation shows which of them go under water as a river rises. Everything runs from elevation data alone: no building database is needed, so the same pipeline works for any area with a LiDAR surface model, in Poland or abroad.

<p align="center"><img src="docs/flood_wroclaw.gif" alt="Flood simulation for the Odra river in Wrocław" width="560"></p>

Engineering thesis at Poznań University of Technology (2026, team project).

This repository contains the code accompanying the paper *A Machine Learning-Based Image Analysis Method for Detecting Flood Hazards in Urban Areas* (submitted). See [Citation](#citation).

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
5. **Impact.** For each step the pipeline counts the flooded area and the flooded buildings, split by water depth at the building: below 0.5 m, 0.5 to 1.5 m, and 1.5 m or more. The result is a table and an animated map.

## Building segmentation

<p align="center"><img src="docs/segmentation_example.png" alt="DSM input, U-Net probability and detected buildings" width="820"></p>

| | |
|---|---|
| Labels | official building footprints (BDOT10k) rasterised onto the DSM grid |
| Tiles | 256 × 256 px (128 × 128 m), heights normalised with the city's 2nd and 98th percentiles |
| Training cities | Poznań, Bydgoszcz, Wrocław |
| Validation city | Warszawa (model selection) |
| Test city | Kraków, used only once for the final evaluation |
| Model | U-Net, ResNet34 encoder pretrained on ImageNet (`segmentation_models_pytorch`), 1 input channel |
| Loss | binary cross-entropy + Dice |
| Optimiser | Adam, learning rate 3·10⁻⁴ with warm-up and cosine decay |
| Augmentation | flips and rotations |
| Training | early stopping after 75 epochs (best validation loss at epoch 50), GPU with mixed precision |

Splitting by city rather than by random tiles avoids leakage: neighbouring tiles of the same district look almost identical, so a random split would inflate the score. Validating on a city the model never saw tests whether it learned the shape of buildings or just the layout of the training cities.

| City | Role | IoU | Dice |
|---|---|---|---|
| Poznań | training | 89.8% | 94.6% |
| Bydgoszcz | training | 85.8% | 92.4% |
| Wrocław | training | 88.4% | 93.8% |
| Warszawa | validation | 84.6% | 91.7% |
| Kraków | test (unseen) | 80.0% | 88.9% |

On Kraków, a city used neither for training nor for model selection, IoU is 5.8 to 9.8 percentage points lower than on the training cities. A simple nDSM-height threshold reaches at most 49.7% IoU on the same Kraków tiles.

<p align="center"><img src="docs/training_curves.png" alt="Training and validation loss and IoU" width="820"></p>

## Flood simulation results

The key question is whether buildings found by the model are good enough for flood analysis. To check it, we ran the same simulation twice for each city: once with the buildings detected by the U-Net and once with the official footprints.

<p align="center"><img src="docs/exposure_model_vs_bdot.png" alt="Flooded buildings: U-Net mask vs official footprints, four cities" width="820"></p>

The two curves almost overlap. Over the whole range from 0 to 8 m of water rise, the share of flooded buildings differs by:

| City | Largest difference |
|---|---|
| Poznań | 3.3 pp |
| Bydgoszcz | 3.3 pp |
| Wrocław | 5.1 pp |
| Warszawa (validation) | 1.7 pp |

On average the difference is 0.4 to 1.4 pp, depending on the city.

pp = percentage points. The curves also show where each city is vulnerable: in the Wrocław frame the jump comes at +5.5 m, in Poznań at +6.5 m and in Warszawa at +6.9 m, while in Bydgoszcz flooding grows gradually.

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

## Repository layout

| Stage | Scripts |
|---|---|
| Data preparation | `rasteryzacja.py` (BDOT10k footprints → building mask on the DSM grid), `precompute.py` (256 × 256 tiles → `.npy`), `pozycje_patchy.py`, `raster_pelny.py`, `daty_nalotow.py` (acquisition dates of the LiDAR sheets) |
| Training | `V3_AGENT.py` |
| Evaluation | `diagnoza_modelu.py`, `test_normalizacji.py`, `krakow_test.py` (independent test city), `baseline_ndsm.py` (nDSM-threshold baseline) |
| Flood simulation | `animacja_miasto.py` (core simulation), `flood_engine.py`, `wyniki_symulacji.py`, `gify_miasta.py`, `grunt_vs_nmt.py`, `wcs_fetch.py` (GUGiK WCS client) |
| Other countries | `kraje_dsm.py` (AHN / swissSURFACE3D / Environment Agency clients), `kraje_klatki.py` |
| Revision analyses and print figures | `extra_analyses/` (`wrazliwosc_ring.py`, `tlo_krakow.py`, `rysunki_druk.py`, `wspolne.py`) |
| Web app | `app.py`, `pages/`, `ui_common.py` |

Code comments and console output are in Polish; figure labels are in English.

## Installation

Python 3.11+ (tested with 3.13 on Windows).

```bash
git clone https://github.com/wiktor77887-bit/ai-flood-risk-detection.git
cd ai-flood-risk-detection
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate

# optional, for GPU: install torch/torchvision for your CUDA version first (https://pytorch.org)
pip install -r requirements.txt
```

`rasterio` and `geopandas` ship wheels with GDAL for Windows, Linux and macOS; no separate GDAL install is needed.

## Trained model

The trained weights (`best_model.pth`, U-Net / ResNet34, ~290 MB) are published as a GitHub Release, not in the repository:

**Download:** [best_model.pth (v1.0)](https://github.com/wiktor77887-bit/ai-flood-risk-detection/releases/download/v1.0/best_model.pth)

SHA-256: `32200518233327128b81a6807079746a7bb5ec4eebfefb79e5a879454911e067`

Download it and put it in the repository root (all scripts and the app look for `best_model.pth` there). With the model you can skip training and go straight to evaluation and simulation.

## Data

No data is included in the repository (the rasters for the four cities take about 15 GB). All sources are public. Scripts expect the files in the repository root under the names below.

### Poland: GUGiK (Geoportal)

| Data | Where | Used as |
|---|---|---|
| NMPT, digital surface model, 0.5 m | [geoportal.gov.pl](https://www.geoportal.gov.pl) → *Pobieranie danych* → NMPT (Arc/Info ASCII `.asc` sheets) or WCS `https://mapy.geoportal.gov.pl/wss/service/PZGIK/NMPT/GRID1/WCS/DigitalSurfaceModel` | `NMPT_POZNAN_CALOSC.tif`, `NMPT_BYDGOSZCZ_CALOSC.tif`, `NMPT_WROCLAW_CALOSC.tif`, `NMPT_WARSZAWA_CALOSC.tif` (sheets merged into one GeoTIFF per city, EPSG:2180, e.g. with QGIS *Merge* or `gdal_merge.py`) |
| NMT, digital terrain model | WCS `https://mapy.geoportal.gov.pl/wss/service/PZGIK/NMT/GRID1/WCS/DigitalTerrainModel` | downloaded automatically by `grunt_vs_nmt.py` and `baseline_ndsm.py` |
| BDOT10k, building footprints (layer `OT_BUBD_A`) | [geoportal.gov.pl: BDOT10k](https://www.geoportal.gov.pl/pl/dane/baza-danych-obiektow-topograficznych-bdot10k/) (GML package per county, *powiat*: `https://opendata.geoportal.gov.pl/bdot10k/schemat2021/<voivodeship>/<county TERYT>_GML.zip`) | rasterised by `rasteryzacja.py` into `idealna_maska_budynkow.tif` (Poznań), `idealna_maska_budynkow_bydgoszcz.tif`, `WROCLAW_maska_budynkow.tif`, `WARSZAWA_maska_budynkow.tif` |

`krakow_test.py` downloads the NMPT sheets and BDOT10k for the Kraków test area by itself.

### Other countries

Downloaded on demand by `kraje_dsm.py` (and by the app's *Pick a place* page); nothing to prepare by hand:

- **Netherlands:** AHN DSM 0.5 m, WCS by PDOK (`https://service.pdok.nl/rws/ahn/wcs/v1_0`), or sheets from [AHN / PDOK](https://service.pdok.nl/rws/actueel-hoogtebestand-nederland/atom/dsm_05m.xml)
- **Switzerland:** swissSURFACE3D Raster 0.5 m, swisstopo STAC catalogue ([swisstopo](https://www.swisstopo.admin.ch/en/height-model-swisssurface3d-raster))
- **England:** Environment Agency LIDAR Composite First Return DSM 1 m, WCS ([environment.data.gov.uk](https://environment.data.gov.uk/survey))

## Reproducing the results in the paper

Run all commands from the repository root. Each script prints its usage in the docstring at the top of the file.

**1. Building masks and training tiles**

```bash
python rasteryzacja.py      # one city per run: set the NMPT / BDOT10k / output file names at the top of the script
python precompute.py        # -> patches_<city>_nmt.npy, patches_<city>_mask.npy
python pozycje_patchy.py    # -> patches_<city>_pozycje.json (tile positions)
python raster_pelny.py      # -> patches_<city>_raster.npy/.json (full normalised raster, used by diagnoza_modelu.py)
```

**2. Training** (optional if you downloaded `best_model.pth`)

```bash
python V3_AGENT.py          # Poznań + Bydgoszcz + Wrocław for training, Warszawa for validation -> best_model.pth
```

**3. Segmentation evaluation**

```bash
python diagnoza_modelu.py   # IoU / precision / recall per city and by building density, sensitivity test, worst tiles
python krakow_test.py       # independent test on Kraków (downloads data, ~several GB) -> krakow_wynik.txt
python baseline_ndsm.py     # nDSM-threshold baseline vs U-Net on Warszawa and Kraków -> baseline_wynik.txt
python test_normalizacji.py # city-wide vs crop-wise height normalisation
```

**4. Flood simulation (Polish cities)**

```bash
python gify_miasta.py --model   # paper frames, U-Net mask -> gify/flood_<city>_model.gif, gify/krzywa_<city>_model.csv
python gify_miasta.py           # same frames, BDOT10k mask (reference curves)
python wyniki_symulacji.py      # flooded area / buildings by depth class -> wyniki_4_3/
python grunt_vs_nmt.py          # estimated ground vs official NMT (Wrocław, Bydgoszcz) -> grunt_nmt/
python daty_nalotow.py          # acquisition dates of the LiDAR data in the paper frames
```

**5. Other countries**

```bash
python kraje_klatki.py          # Maastricht, Basel, York -> kraje/
```

**6. Additional analyses and print-ready figures**

```bash
python extra_analyses/wrazliwosc_ring.py   # sensitivity to the building-ring threshold (RING_FRAC)
python extra_analyses/tlo_krakow.py        # false positives on background tiles, Kraków
python extra_analyses/rysunki_druk.py      # figures at print size -> extra_analyses/fig/
```

`rysunki_druk.py` reads the CSV files from steps 4 and 5, so run those first. `wrazliwosc_ring.py` and `rysunki_druk.py` check that they reproduce the numbers in the paper and stop if they do not.

## Running the app

```bash
streamlit run app.py
```

`best_model.pth` must be in the repository root. The pages under `pages/` (*Pick a place*, *Own .tif file*) download data from the map services above and run the simulation; they do not need the city rasters.

The main page (`app.py`, *City analysis*: Poznań, Warszawa, Wrocław, Bydgoszcz) shows precomputed data, which is not in the repository. Put these files in the repository root, where `<city>` is `poznan`, `warszawa`, `wroclaw` or `bydgoszcz`:

| File | Made by | Needed for |
|---|---|---|
| `patches_<city>_nmt.npy` | `precompute.py` | *Building detection* view (without it the city shows only the flood animation) |
| `patches_<city>_pozycje.json` | `pozycje_patchy.py` | clickable grid of tiles on the satellite map (without it you enter the tile number by hand) |
| `patches_<city>_raster.npy`, `patches_<city>_raster.json` | `raster_pelny.py` | 2 × 2 and 4 × 4 blocks without gaps (optional; without them blocks are assembled from tiles and may have holes) |
| `powodz_warta_poznan.gif`, `powodz_wisla_warszawa.gif`, `powodz_odra_wroclaw.gif`, `powodz_brda_bydgoszcz.gif` | `animacja_miasto.py --city poznan / wroclaw / bydgoszcz` (writes these names directly); for Warszawa use a GIF from `gify_miasta.py --miasta warszawa` renamed to `powodz_wisla_warszawa.gif` | *Flood simulation* view |
| `dane/obrysy.geojson` (optional) | outline of Poland (GUGiK PRG) with a feature whose `properties.typ` is `"polska"` | precise border on the start map; without it a simplified outline is downloaded from GitHub |

A city with none of these files shows a "no data" message; the app still runs.

The app is protected by a login. The password is never stored in plain text: the app compares a PBKDF2-SHA256 hash. Set the credentials as environment variables:

```bash
FLOOD_LOGIN=<login>
FLOOD_SALT=<hex salt>
FLOOD_HASH=<hex PBKDF2-SHA256 hash of the password>
```

or in `.streamlit/secrets.toml` (excluded by `.gitignore`):

```toml
[auth]
login = "<login>"
salt = "<hex salt>"
hash = "<hex hash>"
```

Generate the salt and hash with:

```bash
python -c "import os,getpass,hashlib;s=os.urandom(16);print('salt =',s.hex());print('hash =',hashlib.pbkdf2_hmac('sha256',getpass.getpass().encode(),s,200000).hex())"
```

For local use you can turn the login off with `FLOOD_AUTH=off`. Other optional settings: `FLOOD_MAX_KM`, `FLOOD_MAX_JOBS`, `FLOOD_WCS_WORKERS`, `FLOOD_URL_HOSTS`, `FLOOD_MAX_DOWNLOAD_MB` (see the docstring of `ui_common.py` and `flood_engine.py`).

## Limitations

- The flood model is static: water fills everything below a given level that is connected to the river. It does not model flow, time, embankments that fail, or drainage.
- The ground estimate is weakest under dense vegetation.
- Results abroad depend on how similar the city's buildings are to the Polish training cities.
- For the training cities, the simulated frames can overlap areas the model was trained on. Kraków is the independent test city for segmentation.

## Tech stack

Python · PyTorch · segmentation_models_pytorch · Rasterio / GDAL · GeoPandas · NumPy · Matplotlib · Streamlit · QGIS

## Data sources

- Poland: NMPT (surface model), NMT (terrain model) and BDOT10k building footprints, © Główny Urząd Geodezji i Kartografii, [geoportal.gov.pl](https://www.geoportal.gov.pl)
- England: Environment Agency LIDAR Composite DSM 1 m, © Crown copyright, Open Government Licence v3.0
- Netherlands: AHN, via PDOK
- Switzerland: swissSURFACE3D Raster, © swisstopo

## Citation

If you use this code, please cite:

> W. Cemel, W. Frontczak, W. Giernacki, "A Machine Learning-Based Image Analysis Method for Detecting Flood Hazards in Urban Areas", submitted, 2026.

```bibtex
@unpublished{cemel_frontczak_2026_flood,
  author = {Cemel, Wiktor and Frontczak, Wojciech and Giernacki, Wojciech},
  title  = {A Machine Learning-Based Image Analysis Method for Detecting Flood Hazards in Urban Areas},
  year   = {2026},
  note   = {Submitted}
}
```

## License

Code: [MIT](LICENSE). The data from the sources above keeps its own licence.
