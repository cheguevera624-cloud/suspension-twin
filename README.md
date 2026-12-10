# Suspension Digital Twin: AI-Enabled Ride Comfort Prediction

## Project Goal
End-to-end proof of concept combining **multi-rate sensor simulation & cleaning**, **Kalman filter sensor fusion**, a **2-DOF quarter-car physical digital twin**, **ISO 2631-1 ride comfort evaluation**, and **hybrid physics + ML residual modeling** with **conformal uncertainty quantification**, an **OOD supported-region gate**, and a **UCB damping recommender** — visualized in a 7-page Streamlit dashboard.

## Architecture

```mermaid
flowchart LR
    A["Phase 1: ISO 8608 Road + 2-DOF Quarter-Car Simulator (1000 Hz)"] --> B["Phase 2: Multi-Rate Sensors (noise, delay, dropout, anomalies)"]
    B --> C["Phase 2: Sync, Butterworth Filter, Dropout Mask & Hampel/IForest"]
    C --> D["Phase 3: 5-State Kalman Filter + RTS Smoother (OU Road, NIS Gate)"]
    D --> E["Phase 4: ISO 2631-1 Wk Weighting (aw, VDV, Crest, MTVV)"]
    D --> F["Phase 5: Nominal Quarter-Car Twin Baseline (aw_twin)"]
    E --> G["Phase 5/6: Hybrid Residual LightGBM + 1D-CNN Ensemble"]
    F --> G
    G --> H["Phase 6: Split Conformal Intervals + OOD Gate + UCB Recommender"]
    H --> I["Phase 7: 7-Page Streamlit & Plotly Dashboard"]
```

## Folder Structure
```text
configs/        YAML configuration files (scenarios, sensors, fusion, comfort, models, dashboard)
data/           Generated parquet & CSV artifacts (raw, measured, processed, fused, comfort, models)
src/
  simulator/    ISO 8608 road generator & 2-DOF quarter-car ODE solver
  sensors/      Multi-rate noisy/delayed/faulty sensor simulator
  pipeline/     Cross-correlation sync, filtering, dropout & anomaly handling
  fusion/       5-state Kalman filter, RTS smoother, observability & NIS/NEES checks
  comfort/      ISO 2631-1 Wk filter and comfort metrics
  models/       2s windowed dataset, twin baseline, LightGBM/CNN models, conformal, OOD, recommender, ablation
  dashboard/    7-page Streamlit + Plotly app & cached data loaders
tests/          Pytest test suites for every phase
plots/          Diagnostic & validation plots
mlruns/         Local MLflow experiment tracking
```

## How to Run Each Phase
All parameters are loaded from `configs/*.yaml` with fixed `seed=42`. Activate `.venv` or invoke `.venv\Scripts\python.exe`:

```powershell
# Phase 1: Generate 256 Sobol-sampled quarter-car scenarios (data/raw/)
.venv\Scripts\python.exe -m src.simulator.scenarios

# Phase 2: Simulate faulty multi-rate sensors (data/measured/) and sync/clean (data/processed/)
.venv\Scripts\python.exe -m src.sensors.sensor_sim
.venv\Scripts\python.exe -m src.pipeline.clean

# Phase 3: Run 5-state Kalman filter + RTS smoother (data/fused/)
.venv\Scripts\python.exe -m src.fusion.runner

# Phase 4: Compute ISO 2631-1 comfort metrics (data/comfort/comfort_metrics.parquet)
.venv\Scripts\python.exe -m src.comfort.compute_comfort

# Phase 5: Build 2s overlapping windows (n=2,304), nominal twin baseline, and CV/stress models
.venv\Scripts\python.exe -m src.models.dataset
.venv\Scripts\python.exe -m src.models.twin_baseline
.venv\Scripts\python.exe -m src.models.comfort_model

# Phase 6: Uncertainty (heteroscedastic LGBM + 5-seed 1D-CNN + conformal), OOD gate, recommender, ablation
.venv\Scripts\python.exe -m src.models.phase6_runner
.venv\Scripts\python.exe -m src.models.ablation

# Phase 7: Launch Streamlit dashboard
.venv\Scripts\streamlit.exe run src/dashboard/app.py

# FastAPI + 3D Web App (local development)
.venv\Scripts\uvicorn.exe src.api.main:app --port 8000
npm --prefix web run dev

# Run full pytest suite (33 tests)
.venv\Scripts\python.exe -m pytest -v
```

## Deployment

### 1. FastAPI Backend (Docker)
Build and run the containerized FastAPI inference & playback service (uses `requirements-api.txt` and `Dockerfile`):
```bash
docker build -t suspension-twin-api .
docker run -d -p 8000:8000 --name suspension-api suspension-twin-api
```
Deploy this container to any Docker host (Render, Railway, Fly.io, Google Cloud Run); it binds `0.0.0.0:${PORT:-8000}` and serves `/scenarios`, `/playback/{scenario_id}`, `/predict`, `/recommend`, and `/validation`.

### 2. 3D Web App (Vercel)
`web/vercel.json` configures Vite builds (`npm run build` -> `dist/`).
1. Import the repository in Vercel and set **Root Directory** to `web`.
2. Add the environment variable `VITE_API_URL` pointing to your deployed FastAPI URL (e.g. `https://your-api.onrender.com`; see `web/.env.example` for local default `http://localhost:8000`).
3. Deploy via the Vercel dashboard or CLI:
```bash
cd web
npx vercel --prod
```

## Results Summary (2 s Overlapping Windows: 2,304 CV / 342 Stress)

### Model Comparison (GroupKFold CV vs Stress Split)
| Split | Model | MAE [m/s²] | RMSE [m/s²] | R² |
| :--- | :--- | :---: | :---: | :---: |
| **CV (5-fold)** | `twin_only` | 0.4113 | 0.7855 | 0.7975 |
| **CV (5-fold)** | `baseline` (LightGBM) | **0.1293** | **0.2926** | **0.9719** |
| **CV (5-fold)** | `hybrid` (Twin + LGBM) | 0.1463 | 0.3106 | 0.9683 |
| **CV (5-fold)** | `hybrid+ensemble` (1D-CNN) | 0.1516 | 0.3119 | 0.9681 |
| **Stress** (`A–C, <70` → `D–E, ≥70`) | `twin_only` | 0.9369 | 1.2523 | 0.4691 |
| **Stress** (`A–C, <70` → `D–E, ≥70`) | `baseline` (LightGBM) | 2.3828 | 2.9236 | -1.8937 |
| **Stress** (`A–C, <70` → `D–E, ≥70`) | `hybrid` (Twin + LGBM) | **0.7445** | **1.0585** | **0.6207** |
| **Stress** (`A–C, <70` → `D–E, ≥70`) | `hybrid+ensemble` (1D-CNN) | 0.8095 | 1.3428 | 0.3896 |

- **Conformal 90% Coverage & Width:** CV = **88.4%** (width `0.648 m/s²`), Stress = **83.9%** (width `3.722 m/s²`).
- **OOD / Supported-Region Gate:** CV unsupported rate = **6.6%** (`MAE supported = 0.118` vs `MAE unsupported = 0.706`); Stress unsupported rate = **100.0%**.
- **Damping Recommender:** **96.0% accuracy (48 / 50 scenarios)** matching the ground-truth optimal damping setting.

## Ablation Study
| Variant | CV MAE | CV R² | CV 90% Coverage | Stress MAE | Stress R² | Stress 90% Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full System (Kalman + Physics + Uncertainty + OOD)** | 0.1569 | 0.9628 | **88.4%** | **0.7873** | **0.5953** | **83.9%** |
| **1. No Kalman Fusion (processed signals only)** | **0.1012** | **0.9806** | 88.6% | 2.7554 | -2.5773 | 5.6% |
| **2. No Physics Twin (baseline LightGBM only)** | 0.1335 | 0.9696 | 89.4% | 2.5060 | -2.1110 | 22.2% |
| **3. No Uncertainty / OOD Gate (point pred only)** | 0.1569 | 0.9628 | N/A | 0.7873 | 0.5953 | N/A |

## Limitations
- **Synthetic Data Only:** All road profiles, quarter-car dynamics, sensor noise, delays, dropouts, and faults are generated synthetically; no real vehicle CAN/IMU measurements were used.
- **2-DOF Quarter-Car Simplification:** Neglects pitch, roll, heave-bounce coupling, nonlinear damper/bushing characteristics, and tire-enveloping effects present in full-vehicle dynamics.
- **Nominal Twin Parameters:** The digital twin baseline uses nominal sprung mass (`300 kg`) and `medium` damping, relying on the ML residual model to capture load and damping variations.
- **No Real Vehicle Validation:** ISO 2631-1 comfort metrics and OOD thresholds are not yet calibrated against physical test-track measurements or human subjective ride ratings.

## Screenshots & Diagnostic Plots

### Dashboard Pages (`docs/`)
- **1. Overview:**
  ![Page 1 Overview](docs/page_1_overview.png)
- **2. Raw vs Fused:**
  ![Page 2 Raw vs Fused](docs/page_2_raw_vs_fused.png)
- **3. Simulation:**
  ![Page 3 Simulation](docs/page_3_simulation.png)
- **4. Comfort:**
  ![Page 4 Comfort](docs/page_4_comfort.png)
- **5. Scenario Comparison:**
  ![Page 5 Scenario Comparison](docs/page_5_scenario_comparison.png)
- **6. Damping Recommender:**
  ![Page 6 Damping Recommender](docs/page_6_damping_recommender.png)
- **7. Validation:**
  ![Page 7 Validation](docs/page_7_validation.png)

### Diagnostic Plots (`plots/`)
- **Conformal Calibration & OOD Mahalanobis Distribution:**
  ![Calibration and OOD](plots/phase6_calibration_and_ood.png)
- **Predicted vs True Comfort & Feature Importance:**
  ![Predicted vs True](plots/models_pred_vs_true.png)
  ![Feature Importance](plots/models_feature_importance.png)

## Ride Lab Web App (`web/`)

Interactive React + Vite + TypeScript frontend for the Suspension Digital Twin, featuring a translucent X-ray hypercar (`web/public/models/car.glb`), Dark and Studio White themes, Zustand state management, typed FastAPI client (`VITE_API_URL`, default `http://127.0.0.1:8000`), a 1 kHz Web Worker quarter/half-car solver, Framer Motion comfort gauge, and synced uPlot time-series charts.

### Run Backend & Frontend
```bash
# 1. Start FastAPI backend
.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000

# 2. Start Ride Lab frontend
cd web
npm install
npm run dev
```

Build & test checks:
```bash
npm --prefix web run build
npm --prefix web test
```

### Architecture
```mermaid
flowchart LR
  API["FastAPI (src/api/main.py)\n/scenarios, /playback, /predict, /recommend, /validation"] --> Client["Typed API Client\n(web/src/api/client.ts)"]
  Worker["1 kHz RK4 Web Worker\n(simWorker.ts + ISO 2631 Wk)"] --> Store["Zustand Store\n(useRideLabStore.ts)"]
  Client --> Store
  Store --> Scene["R3F 3D Scene\n(XRayHypercar + MotionEffects + Postprocessing)"]
  Store --> Viz["uPlot Synced Charts,\nComfort Gauge, SHAP & Recommender"]
```

### 3D Asset & License Credit
- **Model location**: `web/public/models/car.glb` (with procedural X-ray hypercar fallback if removed).
- **Credit**: Ferrari 458 model by **vicent091036**, licensed under **CC-BY 4.0**, via `three.js` examples.

### Ride Lab Screenshot (`docs/`)
![Ride Lab 3D Digital Twin](docs/ride_lab_dark.png)

## Deployment

### Backend (Render — Docker Web Service)
1. Create a **New Web Service** on Render connected to this repository, with **Environment: Docker** (uses the root `Dockerfile` and `requirements-api.txt`, serving `demo_data/` at ~36.2 MB).
2. Set environment variables:
   - `DATA_DIR=demo_data`
   - `CORS_ORIGINS=https://<your-vercel-app>.vercel.app,http://localhost:5173`
3. Set the **Health Check Path** to `/health`.
4. **Cold-start note**: On Render's free tier, services spin down after 15 minutes of inactivity; the first request after idle takes ~30–60 s while the container wakes and loads `inference_bundle.joblib`.

### Frontend (Vercel — Vite SPA)
1. Import the repository in Vercel and set **Root Directory** to `web` (`web/vercel.json` configures Vite build, `dist` output, and SPA rewrites).
2. Set the build-time environment variable (also documented in `web/.env.example`):
   - `VITE_API_URL=https://<your-render-backend>.onrender.com`
3. Deploy — Vite embeds `VITE_API_URL` at build time.

## Coding Rules
- Python 3.11+, type hints, docstrings on every function
- All parameters come from YAML files in `configs/`, no hard-coded values
- Fixed random seeds (`seed=42`) for reproducibility
- Write `pytest` tests for every module and run `pytest` before finishing any task
- Split train/test by scenario (`GroupKFold`), never by row
- Log experiments to MLflow (`./mlruns`)
- Do not modify files outside the task scope
