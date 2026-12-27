<div align="center">

# 🌍 GeoMania

### Where on Earth was this photo taken?

Drop in a street-level photo and get a GPS estimate on a map.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![OpenCLIP](https://img.shields.io/badge/OpenCLIP-ViT--L%2F14-6E56CF)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Median error](https://img.shields.io/badge/median%20error-84.77%20km-3b82f6)

<img src="images/ui/hero.jpg" alt="GeoMania locating a mountain road in Guatemala" width="900">

| **84.77 km** | **54.33%** | **91.00%** | **111** |
|:---:|:---:|:---:|:---:|
| median error | test images within 100 km | true region in Top-10 | countries and territories |

</div>

**Contents:** [Demo](#demo) · [How it works](#how-it-works) · [Results](#results) · [Model and data](#model-and-data) · [Quick start](#quick-start) · [API](#api) · [Project structure](#project-structure) · [Limitations](#limitations)

---

## Demo

Upload a photo, press **Find location**, and the guess appears beside it.

<div align="center">
<img src="images/ui/upload.jpg" alt="Upload screen" width="700">
</div>

### Street View examples

These are screenshots taken from Google Street View, not files from the training dataset. Each guess is compared with what is known about where the photo was taken.

| What we know | GeoMania's guess | How it compares |
|---|---|---|
| `RN-9N` painted on the road, a Guatemalan highway | Guatemala (14.92, -90.74) | ✅ Country matches |
| Taken in Northern California | Washington, USA (46.23, -122.52) | 🟡 Right country, wrong state |
| Dutch plates, `S102` city route | Northern Belgium (51.01, 5.30) | 🟡 Netherlands expected, one country off |

**Guatemala**
<img src="images/ui/guatemala.jpg" alt="Prediction in Guatemala for a road marked RN-9N">

**United States** (taken in Northern California)
<img src="images/ui/usa.jpg" alt="Prediction in Washington State for a suburban road">

**Belgium** (the signs say Netherlands)
<img src="images/ui/belgium.jpg" alt="Prediction in northern Belgium for a Dutch city road">

---

## How it works

GeoMania combines two ideas. A **classifier** narrows the world down to a few likely regions, then **image retrieval** looks for visually similar places inside them. The system has three parts: an offline training pipeline, an online prediction pipeline and a web app.

### 1. Training pipeline (offline)

```mermaid
flowchart TD
    A[(107,269 street images<br/>111 countries and territories)] --> B[Read GPS metadata<br/>group identical locations]
    B --> C[Country-stratified split<br/>Train 91,178 · Val 10,727 · Test 5,364]
    C --> D[KD-tree on training coordinates<br/>512 adaptive GeoCells]
    D --> E[Stage 1: frozen ViT-L/14<br/>train the classifier for 15 epochs]
    E --> F[Stage 2: fine-tune the last 7 of 24 blocks,<br/>final norm and projection]
    F --> G[Best checkpoint: epoch 3]
    G --> H[Embed all 91,178 training images]
    H --> I[(Reference database<br/>91,178 × 768)]
```

### 2. Prediction pipeline (online)

```mermaid
flowchart TD
    A([Street photo]) --> B[Fine-tuned OpenCLIP ViT-L/14]
    B --> C[768-D normalised embedding]
    C --> D[Linear classifier 768 → 512<br/>softmax]
    D --> E[Top-10 GeoCells]
    E --> F[Candidate filtering<br/>about 1,780 references]
    R[(Reference database<br/>91,178 embeddings)] --> F
    F --> G[Cosine similarity<br/>keep the Top-100]
    C --> G
    G --> H[DBSCAN with Haversine distance<br/>100 km radius, min. 3 samples]
    H --> W[Temperature-scaled softmax weights<br/>T = 0.05]
    W --> X{Any cluster?}
    X -- yes --> Y[Pick the cluster with the most weight]
    X -- no --> Z[Use all 100 matches]
    Y --> S[Similarity-weighted<br/>spherical centroid]
    Z --> S
    S --> J([Latitude, longitude])
```

| Step | What happens |
|---|---|
| **1. Embed** | The photo becomes a 768-number fingerprint. The image goes through the network once. |
| **2. Classify** | A linear layer scores all 512 GeoCells and keeps the best 10. |
| **3. Retrieve** | Only reference images in those cells are compared, and the 100 closest are kept. |
| **4. Cluster** | Their coordinates are grouped by great-circle distance. The cluster with the most similarity weight wins, not simply the one with the most images. |
| **5. Average** | The winners are averaged on the sphere, which also works across the ±180° line. |

<details>
<summary><b>The maths</b></summary>

Similarity weights, and the score of cluster *c*:

```math
w_i = \frac{\exp(s_i / T)}{\sum_j \exp(s_j / T)} \qquad S_c = \sum_{i \in c} w_i
```

Great-circle distance used by DBSCAN, with Earth radius *R*:

```math
d = 2R \arcsin\sqrt{\sin^2\frac{\Delta\phi}{2} + \cos\phi_1 \cos\phi_2 \sin^2\frac{\Delta\lambda}{2}}
```

Spherical centroid, using weights recomputed inside the winning cluster:

```math
(X, Y, Z) = \sum_i \tilde{w}_i \, (\cos\phi_i \cos\lambda_i,\ \cos\phi_i \sin\lambda_i,\ \sin\phi_i)
```

```math
\hat{\lambda} = \mathrm{atan2}(Y, X) \qquad \hat{\phi} = \mathrm{atan2}(Z, \sqrt{X^2 + Y^2})
```

</details>

### 3. Web app

```mermaid
flowchart LR
    A([Upload a photo]) -- POST /predict --> B[FastAPI<br/>open as RGB]
    B --> C[GeoPredictor<br/>prediction pipeline]
    C -- JSON --> D([Pin on the map<br/>Leaflet + OpenStreetMap])
```

### GeoCells: regions that follow the data

Instead of an even grid, a KD-tree splits the training coordinates into **512 cells with 178–179 training locations each**. Dense areas such as Europe get small cells, and sparse ones get large cells.

![KD-tree GeoCell bounds drawn over the training locations](images/geocells.png)

<sub>Each dot is a training image and each rectangle is the bounding box of one GeoCell. Colours repeat.</sub>

---

## Results

All distance figures are for the full pipeline on **5,364 held-out test images**.

### Distance error

![Share of test images within each distance](images/accuracy.svg)

| Mean | Median | P25 | P75 | P90 | P95 | P99 |
|---:|---:|---:|---:|---:|---:|---:|
| 551.71 km | **84.77 km** | 18.85 km | 245.67 km | 855.45 km | 2,125.43 km | 11,623.76 km |

The mean is far above the median because a small number of predictions land on the wrong side of the world.

| Within | 10 km | 50 km | 100 km | 500 km | 1,000 km | 2,500 km |
|---|---:|---:|---:|---:|---:|---:|
| Test images | 18.55% | 38.80% | 54.33% | 84.23% | 91.42% | 95.71% |

### GeoCell classification

Fine-tuning lifted validation Top-1 accuracy from 30.73% to 42.43%.

| | Top-1 | Top-5 | Top-10 | Top-20 |
|---|---:|---:|---:|---:|
| Frozen backbone (validation) | 30.73% | 69.71% | n/a | n/a |
| Fine-tuned (validation) | 42.43% | 83.63% | 91.60% | n/a |
| Fine-tuned (test) | 42.19% | 82.03% | 91.00% | 95.84% |

### Where it fails

The classifier is the bottleneck. Retrieval only searches the Top-10 cells, so if the true cell is missing the error is far larger.

| True cell in Top-10? | Test images | Median error | Mean error |
|---|---:|---:|---:|
| Yes | 4,880 (91.0%) | 70.10 km | 362.36 km |
| No | 484 (9.0%) | 763.56 km | 2,460.82 km |

Getting the cell into the Top-10 is not a guarantee. The worst test image was off by 18,892 km even though its true cell was ranked eighth.

### By country and territory

Small territories do best, while large countries are much harder, probably because a limited number of images covers only a fraction of their area.

| Lowest median error | Images | Median | Within 100 km |
|---|---:|---:|---:|
| Monaco | 11 | 0.78 km | 100.0% |
| Cocos Islands | 9 | 0.97 km | 100.0% |
| Christmas Island | 40 | 1.09 km | 95.0% |
| Macao | 50 | 1.12 km | 96.0% |
| Gibraltar | 12 | 1.15 km | 83.3% |

| Highest median error | Images | Median | Within 100 km |
|---|---:|---:|---:|
| Russia | 50 | 1,022.63 km | 2.0% |
| United States | 50 | 700.02 km | 6.0% |
| Indonesia | 50 | 690.16 km | 10.0% |
| India | 50 | 584.25 km | 6.0% |
| Italy | 50 | 555.67 km | 12.0% |

<sub>Test sets per region are small, so treat these rankings as descriptive.</sub>

---

## Model and data

| | |
|---|---|
| **Backbone** | OpenCLIP ViT-L/14, DataComp XL weights (`datacomp_xl_s13b_b90k`) |
| **Embedding** | 768-D, L2-normalised |
| **Classifier** | Linear layer, 768 → 512 GeoCells |
| **Stage 1** | Encoder frozen, classifier trained for 15 epochs |
| **Stage 2** | Last 7 of 24 vision blocks, final norm and projection (about 89M trainable parameters) |
| **Checkpoint** | Epoch 3 of stage 2 |
| **Loss and optimiser** | Cross-entropy, AdamW, weight decay 1e-4 |
| **Learning rates** | Vision 1e-5, classifier 1e-4 |
| **Precision** | FP16 mixed precision |
| **Reference database** | 91,178 embeddings, training split only |

Images come from the [StreetView by Country](https://www.kaggle.com/datasets/sylshaw/streetview-by-country) dataset on Kaggle.

| Split | Images |
|---|---:|
| Train | 91,178 |
| Validation | 10,727 |
| Test | 5,364 |
| **Total** | **107,269** |

Images with identical coordinates are grouped as one location, and locations are split by country (seed 42), so the same GPS point never appears in two splits.

### Model files

The first run downloads about 2 GB from [JoshiPranav19/GeoMania](https://huggingface.co/JoshiPranav19/GeoMania) on Hugging Face. Later runs use the local copies.

| File | Size | Saved to |
|---|---|---|
| `best_finetuned_geolocation.pt` | about 1.71 GB | `models/` |
| `final_reference_embeddings.pt` | about 282 MB | `data/` |

---

## Quick start

You need Python 3 and a few GB of free disk space. A GPU is used if PyTorch can see one, but is not required.

```bash
git clone https://github.com/Pranav19joshi/GeoMania.git
cd GeoMania
```

**Windows**

```powershell
.\setup.bat
.\run.bat
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app
```

Open http://127.0.0.1:8000 and upload a street photo.

---

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Web page |
| `GET` | `/health` | Model status and device |
| `POST` | `/predict` | Locate a JPG, PNG or WEBP sent as the form field `image` |

```bash
curl -F "image=@photo.jpg" http://127.0.0.1:8000/predict
```

```jsonc
{
  "latitude": 51.0085,
  "longitude": 5.3037,
  "method": "dbscan_v2",
  "top_similarity": 0.592,
  "candidate_count": 1780,
  "retrieval_count": 100,
  "cluster": { "size": 100, "num_clusters": 1, "noise_points": 0 /* ... */ },
  "top_geocells": [ { "geocell_id": 234, "probability": 0.098 } /* ... */ ],
  "timing": { "total_ms": 458 /* ... */ }
}
```

### Settings

Change these in [`src/config.py`](src/config.py).

| Setting | Default | Meaning |
|---|---|---|
| `TOP_GEOCELLS` | 10 | Regions searched |
| `RETRIEVAL_K` | 100 | Lookalike images kept |
| `DBSCAN_EPS_KM` | 100.0 | Cluster radius |
| `DBSCAN_MIN_SAMPLES` | 3 | Smallest cluster |
| `SIMILARITY_TEMPERATURE` | 0.05 | Lower values favour the closest matches |

---

## Project structure

```
GeoMania/
├── app/
│   ├── main.py              # FastAPI application
│   └── static/              # Web page (HTML, CSS, JS)
├── src/
│   ├── artifacts.py         # Finds or downloads the model files
│   ├── config.py            # Paths and settings
│   ├── model.py             # OpenCLIP and GeoCell classifier
│   ├── retrieval.py         # Similarity search
│   ├── clustering.py        # DBSCAN and spherical centroid
│   └── predictor.py         # End-to-end pipeline
├── data/                    # Image metadata and GeoCell definitions
├── images/                  # README pictures
├── models/                  # Downloaded model (not in Git)
├── setup.bat                # Windows install
├── run.bat                  # Windows start
└── requirements.txt
```

---

## Limitations

- The split is random within each country, not separated by distance. No test image shares exact coordinates with a training image, but 24% have one within 1 km (median distance to the nearest: 5.2 km). Results on a geographically separated test set would probably be worse.
- Search is restricted to the Top-10 cells. If the true cell is missed, the correct region usually cannot be recovered.
- Coverage is uneven, so rural areas, remote regions and large countries are less reliable.
- Similar roads, plants and buildings appear in different parts of the world, which can cause very large errors.
- Built for street-level imagery. Indoor photos, close-ups and landmarks are outside what it was trained on.
- The map and fonts in the web page load from the internet.

A larger version trained on OSV-5M is in progress.

---

## Credits

[OpenCLIP](https://github.com/mlfoundations/open_clip) · [StreetView by Country](https://www.kaggle.com/datasets/sylshaw/streetview-by-country) · [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors · [Leaflet](https://leafletjs.com). Demo photos are Google Street View captures, © Google.
