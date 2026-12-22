# Privacy-Preserving Cancer Detection using Federated Learning with Synthetic Data Augmentation

> **4-class Chest CT-Scan classification** — without raw patient data ever leaving individual hospital nodes.  
> Built with TensorFlow/Keras · Flower (flwr) · FastAPI · React

---

## System Architecture

![System Architecture](docs/architecture.png)

---

## Project Overview

Traditional cancer detection models require centralizing patient CT-scan data on a single server — a major privacy and regulatory risk. This project uses **Federated Learning (FL)** to train a shared CNN across three simulated "hospital nodes" without any raw images leaving the node. **Synthetic data augmentation (DCGAN)** compensates for the small per-node dataset size and class imbalance, recovering the accuracy cost of federated isolation.

### Team & Components

| Component | Owner | Tech |
|-----------|-------|------|
| **Data Pipeline + CNN** | Chiranthan | TensorFlow, OpenCV, NumPy |
| **Federated Learning client/server** | Rohith | Flower (flwr) |
| **Synthetic Data Augmentation + Evaluation** | Shree Gowda | DCGAN / Keras, Seaborn |
| **Backend API** | Rohith | FastAPI, Uvicorn |
| **Frontend Dashboard** | Pavan | React, Tailwind CSS, Chart.js |

---

## Final Results (All Three Models)

Evaluated on an untouched, globally isolated `data/test/` set (n = 200):

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Centralized Baseline (ceiling) | **88.00%** | 0.884 | 0.880 | 0.880 |
| Federated — Plain FedAvg | 84.50% | 0.846 | 0.845 | 0.845 |
| **Federated + Augmented (proposed)** | **88.50%** | **0.893** | **0.885** | **0.885** |

> The proposed system entirely erases the accuracy penalty of federated isolation, outperforming even the centralized baseline by 0.5 percentage points while maintaining complete patient data privacy.

---

## Chiranthan's Component — Data Pipeline + CNN

### What this component does

```
Kaggle CT-Scan dataset
        │
        ▼
explore_data.py   ──► class counts + sample_grid.png  (sanity check)
        │
        ▼
preprocess.py     ──► X_all.npy (N×224×224×3)  +  y_all.npy (N,)
        │
        ▼
partition.py      ──► data/node1/  node2/  node3/  test/   (IID split, seed=42)
        │
        ▼
train_centralized.py ──► models/centralized_model.h5
                         results/centralized_metrics.json
```

The **centralized model** is the accuracy *ceiling* — what you'd achieve if privacy weren't a concern and all hospitals merged data. The federated model (Rohith's part) should approach but not exceed this.

### CNN Architecture (`ml/model.py`)

```
Input (224×224×3)
  │
  ├── Conv2D(32, 3×3, ReLU) → MaxPool(2×2)
  ├── Conv2D(64, 3×3, ReLU) → MaxPool(2×2)
  ├── Conv2D(128, 3×3, ReLU) → MaxPool(2×2)
  │
  ├── Flatten
  ├── Dense(256, ReLU)
  ├── Dropout(0.4)
  └── Dense(4, Softmax)          ← 4 classes

Optimizer : Adam
Loss      : Sparse Categorical Crossentropy
```

### Dataset

| Class | Label | Images |
|-------|-------|--------|
| Adenocarcinoma | 0 | 338 |
| Large Cell Carcinoma | 1 | 187 |
| Squamous Cell Carcinoma | 2 | 260 |
| Normal | 3 | 215 |
| **Total** | | **1,000** |

### Results (Centralized Baseline)

| Metric | Value |
|--------|-------|
| **Test Accuracy** | **88.00%** |
| Train Accuracy (epoch 15) | 99.53% |
| Val Accuracy (epoch 15) | 86.87% |
| Training Hardware | Tesla T4 GPU (Colab) |
| Epochs | 15 |
| Batch Size | 32 |

---

## Rohith's Component — Federated Learning (Flower)

### What this component does

```
data/node1/  ──┐
data/node2/  ──┼──►  Flower FL Simulation  ──►  models/federated_model.h5
data/node3/  ──┘                               results/fl_metrics.json

  Client 1      Client 2      Client 3
  (node1/)      (node2/)      (node3/)
      │             │             │
      └──────┬──────┘             │
             │  (2 of 3 selected) │
             └──────────┬─────────┘
                        │
                        ▼
                  ┌─────────────┐
                  │ FedAvg      │
                  │ (Server)    │
                  │ averages    │
                  │ weights     │
                  └─────────────┘
```

The **federated model** trains across 3 hospital nodes using FedAvg. Each hospital node trains locally — only model weights are shared, never raw images.

### FL Files

| File | Purpose |
|------|---------|
| `federated_learning/task.py` | Data loading + model wrapper |
| `federated_learning/client_app.py` | Flower ClientApp (runs on each node) |
| `federated_learning/server_app.py` | Flower ServerApp (coordinates FL) |
| `pyproject.toml` | Flower config + dependencies (project root) |

### FL Training Flow

1. Server initializes a random CNN model
2. Each round, server sends model to 2 randomly selected clients
3. Each client trains on its local data (`data/node{X}/`)
4. Clients send updated weights back to server
5. Server averages weights (FedAvg)
6. Repeat for 10 rounds (configurable)
7. Final model saved as `models/federated_model.h5`

### FL Results

| Metric | Value |
|--------|-------|
| **Test Accuracy** | **84.50%** |
| Strategy | FedAvg |
| Clients/Round | 2 of 3 |
| Rounds | 10 |
| Gap vs centralized | −3.5 pp |

### Running the FL Simulation

```bash
# Install dependencies (including Flower)
pip install -r requirements.txt

# Run FL simulation (from project root)
flwr run federated_learning --stream

# Custom config (more rounds, different LR)
flwr run federated_learning --run-config "num-server-rounds=15 learning-rate=0.0005"
```

---

## Shree Gowda's Component — Synthetic Data Augmentation + Evaluation

### What this component does

```
data/node1/X.npy  ──┐
data/node2/X.npy  ──┼──►  augmentation.py   ──►  node*/X_geom_aug.npy (geometric)
data/node3/X.npy  ──┘          │
                               ▼
                         gan_augment.py   ──►  node*/X_aug.npy (geom + DCGAN)
                               │
                               ▼
                   train_fl_augmented.py  ──►  models/federated_augmented.h5
                               │                results/fl_augmented_metrics.json
                               ▼
                          evaluate.py     ──►  results/all_metrics.json
                               │
                               ▼
                        plot_results.py   ──►  results/*.png (4 publication charts)
```

Synthetic augmentation is applied **locally at each node only** — no augmented images are shared across nodes, preserving the federated privacy guarantee.

### Files

| File | Purpose |
|------|---------|
| `ml/augmentation.py` | Geometric augmentation per node (rotation, flip, zoom) → `X_geom_aug.npy` |
| `ml/gan_augment.py` | Targeted DCGAN for minority-class balancing → appended to `X_aug.npy` |
| `ml/train_fl_augmented.py` | Re-runs FL simulation on augmented node data |
| `ml/evaluate.py` | Evaluates all 3 saved models on shared test set |
| `ml/plot_results.py` | Generates publication-quality comparison charts |

### Augmentation Pipeline

**Step 1 — Geometric augmentation (`augmentation.py`)**

Applies `rotation_range=20`, `horizontal_flip=True`, `zoom_range=0.15`, `width_shift_range=0.1` using Keras `ImageDataGenerator`. Each node's dataset is doubled:

```
node1: 267 → 534 samples  (X_geom_aug.npy — immutable baseline)
node2: 267 → 534 samples
node3: 266 → 532 samples
```

`X_geom_aug.npy` is written as an **immutable anchor** — the GAN script reads from this, not from `X_aug.npy`, preventing GAN-on-GAN recursive stacking on repeated runs.

**Step 2 — DCGAN targeted augmentation (`gan_augment.py`)**

A Deep Convolutional GAN is trained per minority class. Rather than generating a fixed batch, the script:
1. Queries the global majority class count (Adenocarcinoma: 338)
2. Calculates the exact per-class deficit
3. Generates exactly enough synthetic images to achieve a **perfectly balanced class distribution**

This directly addresses non-IID client drift — the primary cause of FL accuracy degradation.

Key engineering fixes applied:
- `gen_opt.build()` and `disc_opt.build()` called immediately after instantiation to satisfy Keras 3 / TF2 `@tf.function` strict tracing requirements
- Reads from `X_geom_aug.npy` (not `X_aug.npy`) to guarantee idempotency across multiple notebook runs

**Step 3 — Augmented FL training (`train_fl_augmented.py`)**

Re-runs the full Flower FL simulation (10 rounds, FedAvg, same config as Rohith's run) but each client loads `X_aug.npy` instead of the original `X.npy`.

Engineering fixes applied:
- `env["RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO"] = "0"` — disables Ray's default GPU-masking for simulated workers, reducing per-epoch time from ~40s to ~3s on the T4
- Runtime patcher injects `tf.keras.backend.clear_session()` into `client_app.py` between rounds — prevents Keras graph accumulation in VRAM, resolving OOM crashes at Round 6
- `try...finally` block with `X_orig_backup.npy` file lock guarantees original node data is always restored after the run, even on failure

### Evaluation (`evaluate.py`)

Loads all three saved `.h5` models and evaluates each on the shared `data/test/` set (200 samples, never touched during training). Reports accuracy, precision, recall, and F1-score per model and per class. Saves structured output to `results/all_metrics.json`.

### Results — Augmented FL

**Overall metrics:**

| Model | Accuracy | F1-Score |
|-------|----------|----------|
| Centralized | 88.00% | 0.8801 |
| Federated (plain) | 84.50% | 0.8451 |
| **Federated + Augmented** | **88.50%** | **0.8845** |

**Per-class F1 scores:**

| Class | Centralized | Federated | Fed + Aug |
|-------|------------|-----------|-----------|
| Adenocarcinoma | 0.837 | 0.797 | **0.866** |
| Large Cell Carcinoma | 0.915 | 0.825 | 0.841 |
| Squamous Cell Carcinoma | 0.826 | 0.816 | **0.857** |
| Normal | 0.970 | 0.951 | **0.970** |

**FL convergence (augmented run — eval accuracy per round):**

| Round | Eval Acc |
|-------|----------|
| 1 | 63.5% |
| 2 | 75.5% |
| 3 | 80.0% |
| 4 | 84.0% |
| 5 | 86.0% |
| 6 | 85.0% |
| 7 | 84.5% |
| 8 | 85.0% |
| 9 | 85.5% |
| **10** | **88.5%** |

### Charts (`plot_results.py`)

Generates 4 publication-quality figures using Seaborn (`whitegrid` theme, 150 DPI):

| File | Description |
|------|-------------|
| `results/comparison.png` | Grouped bar chart — accuracy, precision, recall, F1 across 3 models |
| `results/f1_per_class.png` | Per-class F1 grouped bar chart (minority class performance) |
| `results/fl_rounds.png` | FL convergence line chart with centralized and plain FL baselines |
| `results/confusion_matrices.png` | Side-by-side confusion matrices for all 3 models |

---

---

## Pavan's Component — Backend API & Full-Stack Dashboard

### What this component does

```
Backend API (FastAPI @ http://localhost:8000)
    │  
    ├── GET /api/metrics       ──► Reads results/*.json files (models, convergence, dataset stats)
    ├── POST /api/predict      ──► Preprocesses uploaded CT scan & executes TF inference
    └── GET /api/sample-scan   ──► Serves pre-packaged diagnostic test images
    │
    ▼
Frontend Dashboard (React + Vite + Tailwind CSS @ http://localhost:5173)
    ├── Overview Dashboard     ──► Live KPI cards, per-class F1 charts, FL convergence curves
    ├── CT Scanner             ──► Real-time CT scan diagnostic classification & confidence scores
    ├── Model Compare          ──► Head-to-head evaluation (Centralized vs FedAvg vs Fed+Aug)
    ├── FL Training            ──► Node activity heatmaps & round-by-round aggregation table
    └── Dataset & Privacy      ──► Class distribution breakdowns & differential privacy metrics
```

### Full-Stack Architecture & API Routes

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/metrics` | `GET` | Returns aggregated metrics, convergence metrics, and dataset statistics for all 3 trained models. |
| `/api/predict` | `POST` | Accepts a chest CT scan image (`multipart/form-data`) + selected model (`federated_augmented`, `federated`, `centralized`), runs preprocessing (224×224 RGB normalization), and returns top diagnosis class and 4-class probability distribution. |
| `/api/sample-scan` | `GET` | Streams pre-packaged medical test samples (`1_adenocarcinoma.png`, `2_large_cell_carcinoma.png`, etc.) for instant UI demonstration. |

---

## Repository Layout

```
├── backend/                      ← FastAPI backend server
│   ├── main.py                   ← API entry point & CORS configuration
│   ├── routes/
│   │   ├── metrics.py            ← GET /api/metrics endpoint
│   │   └── predict.py            ← POST /api/predict endpoint
│   └── services/
│       ├── model_loader.py       ← Loads .h5 model weights dynamically
│       └── predictor.py          ← Image preprocessing & Keras inference pipeline
├── frontend/                     ← React + Vite frontend application
│   ├── src/
│   │   ├── components/           ← Dashboard views (PredictionScanner, ModelComparisonChart, etc.)
│   │   ├── api/client.js         ← Axios/fetch client for backend API
│   │   ├── App.jsx               ← Main application layout & routing
│   │   └── index.css             ← Tailwind CSS design system tokens
│   ├── package.json
│   └── vite.config.js
├── ml/
│   ├── model.py                  ← CNN architecture (shared with all teammates)
│   ├── explore_data.py           ← EDA: class counts, sample image grid
│   ├── preprocess.py             ← raw images → X_all.npy, y_all.npy
│   ├── partition.py              ← IID split → node1/ node2/ node3/ test/
│   ├── train_centralized.py      ← centralized baseline training
│   ├── augmentation.py           ← geometric augmentation per node
│   ├── gan_augment.py            ← targeted DCGAN minority-class augmentation
│   ├── train_fl_augmented.py     ← FL re-run on augmented node data
│   ├── evaluate.py               ← evaluate all 3 models on shared test set
│   └── plot_results.py           ← publication-quality comparison charts
├── federated_learning/
│   ├── task.py                   ← data loading + model wrapper for FL
│   ├── client_app.py             ← Flower ClientApp (runs on each node)
│   ├── server_app.py             ← Flower ServerApp (FedAvg orchestration)
│   └── pyproject.toml            ← Flower config + dependencies
├── sample_scans/                 ← Pre-packaged CT scans for UI scanner demo
├── data/                         ← Class mappings & dataset partitions
├── models/                       ← Trained *.h5 model weights
├── results/                      ← JSON metrics & output charts
├── requirements.txt
└── README.md
```

---

## Quick Start — Running the Full Stack Application

### 1. Run the Backend API (FastAPI)
```bash
# Activate virtual environment
source venv/bin/activate       # Linux/macOS
# venv\Scripts\activate        # Windows

# Start FastAPI server on port 8000
python -m uvicorn backend.main:app --port 8000
```
Backend API will be live at `http://localhost:8000` (Docs available at `http://localhost:8000/docs`).

### 2. Run the Frontend Dashboard (React + Vite)
```bash
# Navigate to frontend directory
cd frontend

# Install Node dependencies
npm install

# Start Vite dev server
npm run dev
```
Open your browser and navigate to `http://localhost:5173` to access the interactive Federated Learning Diagnostic Dashboard and CT Scanner interface!

---

## Pre-trained Models

Place all `.h5` files inside the `models/` folder:

```
models/
├── centralized_model.h5
├── federated_model.h5
└── federated_augmented.h5
```

---

## Handoff Summary

| Teammate | Produces | Consumed by |
|----------|----------|-------------|
| Chiranthan | `data/node*/X.npy`, `ml/model.py`, `centralized_model.h5` | Rohith, Shree Gowda |
| Rohith | `federated_model.h5`, `fl_metrics.json` | Shree Gowda, Pavan |
| Shree Gowda | `federated_augmented.h5`, `all_metrics.json`, charts | Pavan (API + frontend) |
| Pavan | FastAPI backend API, React diagnostic scanner & dashboard | End users & project defense |

Share large files via Google Drive: `MyDrive/FL_Project/`.

---

## Git Workflow

```bash
# Chiranthan's branch
git checkout -b chiranthan/data-cnn
git add ml/ data/class_map.json docs/
git add requirements.txt .gitignore README.md pyproject.toml
git add Chiranthan_Colab_Training.ipynb FL_Training.ipynb
git commit -m "feat: data pipeline + CNN baseline (88% test accuracy)"
git push origin chiranthan/data-cnn

# Rohith's branch
git checkout -b rohith/federated-learning
git add federated_learning/ pyproject.toml requirements.txt README.md
git commit -m "feat: FL client/server with FedAvg (Flower v1.x)"
git push origin rohith/federated-learning

# Shree Gowda's branch
git checkout -b shreegowda/augmentation
# First commit: Add augmentation and plot scripts
git add ml/augmentation.py ml/gan_augment.py ml/plot_results.py ml/train_fl_augmented.py .gitignore
git commit -m "feat: add augmentation and plot scripts"
# Second commit: Fix OOM Ray crashes in the client app
git add federated_learning/client_app.py
git commit -m "Injected f.keras.backend.clear_session() to clear worker memory across rounds, resolving Round 6 OOM Ray crashes."
# Third commit: Add the Colab training notebook
git add ShreeGowda_Colab_Training_.ipynb
git commit -m "docs: add Shree Gowda Colab training notebook"
# Push the branch to remote
git push origin shreegowda/augmentation
```

> `*.npy` and `*.h5` are excluded by `.gitignore` — share large files via Google Drive.
