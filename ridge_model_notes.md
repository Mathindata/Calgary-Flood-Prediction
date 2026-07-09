# Alberta Streamflow Forecasting
**Bow · Oldman · Athabasca Rivers**

Monthly and weekly discharge prediction using Regression, Gaussian Process, LSTM, and Transformer models.

---

## Project Structure

```
alberta_streamflow/
├── notebooks/
│   ├── 01_data_acquisition.ipynb     ← HYDAT, ERA5, CAMELS-spat, climate indices
│   ├── 02_topography.ipynb           ← SRTM DEM, watershed delineation, topo maps
│   ├── 03_feature_engineering.ipynb  ← Features at monthly + weekly scale
│   ├── 04_models.ipynb               ← Ridge · GP · LSTM · Transformer
│   └── 05_visualization.ipynb        ← Hydrographs, radar, scatter, seasonal NSE
├── src/                              ← (place any reusable .py modules here)
├── data/
│   ├── raw/
│   │   ├── streamflow/               ← HYDAT daily + monthly CSVs
│   │   ├── climate_indices/          ← PDO, ENSO, NAO, AO, AMO, PNA, SOI
│   │   ├── soil_moisture/            ← ERA5 Layer-1 + PCA components
│   │   ├── topography/               ← SRTM GeoTIFFs per basin
│   │   └── camels/                   ← CAMELS-spat attribute CSVs
│   └── processed/
│       ├── {River}_monthly_features.csv
│       ├── {River}_weekly_features.csv
│       ├── all_rivers_monthly_features.csv
│       └── basin_topography_stats.csv
└── outputs/
    ├── figures/                      ← All PNG outputs
    ├── models/                       ← Saved PyTorch weights (.pt)
    └── predictions/                  ← Per-model per-river CSVs with obs + pred + CI
```

**All data is persisted on Google Drive** at `MyDrive/alberta_streamflow/`.

---

## Gauge Stations

| River      | WSC Station | Location                    | Record start |
|------------|-------------|------------------------------|--------------|
| Bow        | 05BH004     | Bow River at Calgary         | 1911         |
| Oldman     | 05AD007     | Oldman River near Lethbridge | 1908         |
| Athabasca  | 07BE001     | Athabasca River at Athabasca | 1913         |

---

## Running Order

Run the notebooks **in sequence** on Google Colab:

### Step 1 — Data Acquisition (`01_data_acquisition.ipynb`)
**What it does:**
- Downloads the full **HYDAT** SQLite database (~300 MB) from ECCC
- Extracts daily and monthly discharge for all 3 gauges
- Downloads 9 global **climate indices** (PDO, ENSO, NAO, AO, AMO, PNA, SOI) from NOAA/CRU
- Downloads **ERA5 soil moisture** via CDS API (requires free account)
- Downloads **CAMELS-spat** basin attributes from Zenodo

**Credentials needed:**
- ERA5: register at https://cds.climate.copernicus.eu → add UID + key
- OpenTopography (optional, for 30m DEM): register at https://opentopography.org

### Step 2 — Topography (`02_topography.ipynb`)
**What it does:**
- Downloads SRTM 90m DEM tiles for each basin via OpenTopography API
- Delineates watershed boundaries using **pysheds** (D8 flow direction)
- Plots **hillshaded topographic maps** + hypsometric curves per basin
- Exports an Alberta overview map with all 3 basins

### Step 3 — Feature Engineering (`03_feature_engineering.ipynb`)
**What it does:**
- Builds the modelling-ready feature matrix for monthly and weekly scales
- Feature families: lagged flow, rolling statistics, climatological anomaly,
  temporal sin/cos encoding, Fourier harmonics, climate index lags,
  soil moisture PCA components
- Saves per-river and combined multi-basin datasets

### Step 4 — Models (`04_models.ipynb`)
**What it does:**
- **Ridge Regression** — regularized linear model with cross-validated alpha; SHAP interpretation
- **Gaussian Process** (GPyTorch) — composite kernel (trend + annual + teleconnection);
  native 95% credible intervals
- **LSTM** (PyTorch) — 2-layer, MC Dropout uncertainty, entity-aware embedding
- **Transformer** (PyTorch) — encoder-only, pre-LN, Huber loss, cosine LR schedule,
  MC Dropout uncertainty
- Expanding-window cross-validation (last 15 years as rolling test)
- Saves predictions + uncertainty bounds for every model, river, and frequency

### Step 5 — Visualization (`05_visualization.ipynb`)
**What it does:**
- Hydrograph comparison (observed vs. all 4 models, with uncertainty ribbons)
- Radar chart (NSE, KGE, Skill across models and rivers)
- Seasonal NSE breakdown by calendar month
- Observed vs. predicted scatter plots (warm/cold season coloring)
- Final metrics summary table

---

## Models

### Ridge Regression
- `RidgeCV` with `alphas = logspace(-3, 3, 20)`, 5-fold inner CV
- `StandardScaler` in pipeline
- Feature importance from absolute coefficients

### Gaussian Process (GPyTorch)
Composite kernel:
```
k(t,t') = k_trend(t,t') + k_annual(t,t') + k_teleconn(t,t')
```
- `k_trend`: Matérn-3/2 (slow decadal variation)
- `k_annual`: Periodic × Matérn-5/2 (annual cycle with varying amplitude)
- `k_teleconn`: Rational Quadratic (multi-scale ENSO/PDO)
- Trained by marginal likelihood maximization (type-II ML, Adam optimizer)
- Output: full posterior predictive distribution → 95% credible intervals

### LSTM
- 2 layers, hidden dim 128, MC Dropout (p=0.3)
- Sequence length: 12 months / 26 weeks
- Loss: MSE, Optimizer: Adam + ReduceLROnPlateau
- Gradient clipping at 1.0

### Transformer
- 3 encoder layers, 4 attention heads, d_model=64, FFN dim=256
- Pre-layer normalization (`norm_first=True`) for training stability
- Huber loss (delta=0.5) for outlier robustness
- Cosine annealing LR schedule
- MC Dropout for uncertainty

---

## Evaluation Metrics

| Metric | Formula | Perfect | Baseline |
|--------|---------|---------|----------|
| RMSE   | √(mean((obs-sim)²)) | 0 | — |
| NSE    | 1 − Σ(obs-sim)²/Σ(obs-mean)² | 1 | 0 = predict mean |
| KGE    | 1 − √((r-1)²+(β-1)²+(γ-1)²) | 1 | — |
| Skill  | 1 − RMSE_model/RMSE_clim | 1 | 0 = predict mean |

---

## Key Dependencies

```
torch>=2.0        gpytorch>=1.11    scikit-learn>=1.3
pandas>=2.0       numpy>=1.24       xarray>=2023
pysheds           rasterio          cartopy
cdsapi            matplotlib        seaborn
shap              einops
```

Install in Colab:
```python
!pip install torch gpytorch scikit-learn pandas numpy xarray pysheds rasterio cdsapi shap einops
```
