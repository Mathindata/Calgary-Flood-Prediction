# Alberta Streamflow Forecasting
**Bow · Oldman · Athabasca Rivers**

Monthly and weekly discharge forecasts for three Alberta rivers from 100+ years of hydrometric, weather, climate-index, soil-moisture and terrain data. Models: Ridge regression, Gaussian process, LSTM and Transformer.

> **Status (November 2026).** The first Ridge results looked close to perfect. Stricter checks (notebook 05) showed that this was **target leakage**: some flow features included the month being predicted. This README reports what the checks found and what still holds. The fix is a one-step shift of those features, followed by a rerun of notebooks 04 and 05.

---

## Main finding: the near-perfect scores were target leakage

**What looked wrong.** Trained on 2005 onward and tested on earlier years, the one-step Ridge model scores NSE = 1.000 in every decade from the 1960s to the 2000s. Real monthly forecasts of river flow are not that good.

**The test that exposed it.** In a recursive forecast, the lagged flow features are built from the model's own earlier predictions instead of the observed record. NSE then falls below zero for all three rivers, so the long-term mean predicts better.

| River | One-step NSE | Recursive NSE | Test months |
|---|---|---|---|
| Bow | 0.981 | −0.552 | 1,102 |
| Oldman | 0.989 | −5.003 | 1,001 |
| Athabasca | 0.902 | −2.834 | 919 |

*Ridge trained on 2005 onward, tested before 2005. By decade: `outputs/tables/trained_post2005_tested_pre2005_by_decade.csv`.*

**The cause.** In `03_feature_engineering.ipynb`, these features are computed without a one-step shift, so the value for month *t* contains the flow of month *t*:

- `Q_log_roll3`, `Q_log_roll6`, `Q_log_roll12` and `Q_log_std3/6/12` use `Q_log.rolling(w)` with no `.shift(1)`;
- `Q_anomaly` and `Q_std_anomaly` are `Q − monthly climatology` for the same month.

For example, `Q_log_roll3` at month *t* is the mean of log Q at *t*, *t−1* and *t−2*. Together with `Q_log_lag1` and `Q_log_lag2`, it contains the target exactly. The fitted model uses this: for Bow, `Q_log_roll3` gets +1.29 and the two lags −0.50 each. Permutation importance points the same way: for Bow and Oldman, `Q_log_roll3` is far ahead of every other feature.

![Ridge permutation importance](outputs/figures/ridge_permutation_importance.png)

In the recursive test the rolling mean is rebuilt from earlier months only, so the leaked information is gone and the learned combination no longer works.

---

## What still holds

A Ridge model with **no flow features at all** cannot leak the target. It uses only weather, snow, soil moisture, climate indices and season. It still beats persistence (copying last month's flow) on all three rivers:

| River | Ridge without flow features (NSE) | Persistence (NSE) | GP, monthly (NSE)* |
|---|---|---|---|
| Bow | 0.773 | 0.264 | 0.565 |
| Oldman | 0.328 | 0.256 | 0.068 |
| Athabasca | 0.691 | 0.480 | 0.712 |

*Monthly, expanding-window evaluation over the last 15 years. \*The GP is scored on the last 8 years only, and its inputs are the 14 highest-variance features, which can include the leaking ones.*

The other checks in notebook 05, with leaky features still in, are in `outputs/tables/`. The Ridge residuals are autocorrelated for all three rivers (lag-1 autocorrelation 0.21 to 0.44, Ljung–Box p < 0.01), so the model is also missing structure.

---

## Next steps

1. In `03_feature_engineering.ipynb`, add `.shift(1)` to the rolling mean and std features and to `Q_anomaly` / `Q_std_anomaly`, at both monthly and weekly scale.
2. Rerun notebook 04 and the checks in notebook 05, and replace the tables above.
3. Check the GP's prediction intervals: how often the observed flow falls inside the 95% band.

---

## Project Structure

```
Calgary-Flood-Prediction/
├── notebooks/
│   ├── 01_data_acquisition.ipynb     ← HYDAT, ECCC weather, climate indices, ERA5, CAMELS-spat
│   ├── 02_topography.ipynb           ← SRTM DEM, watershed delineation, topo maps
│   ├── 03_feature_engineering.ipynb  ← Features at monthly + weekly scale
│   ├── 04_models.ipynb               ← Ridge · GP · LSTM · Transformer
│   └── 05_ridge_diagnostics.ipynb    ← Ridge development + stricter checks (text outputs saved)
├── outputs/
│   ├── figures/                      ← Figures from notebooks 03 and 05
│   └── tables/                       ← Results from notebooks 04 and 05 as CSV
├── teaching/
│   └── gp_intuition/                 ← "How a Gaussian process learns" figure + script (toy data)
└── ridge_model_notes.md              ← Notes on metrics and the Ridge model
```

Raw and processed data are kept out of version control, on Google Drive at `MyDrive/alberta_streamflow/`.

**State of the saved runs.** Notebook 04 ran the Ridge model (monthly and weekly) and the GP (monthly). The weekly GP, LSTM and Transformer did not finish in this run, because Colab ran out of memory. Their code is in the notebook.

---

## Gauge Stations

| River      | WSC Station | Location                    | Record start |
|------------|-------------|------------------------------|--------------|
| Bow        | 05BH004     | Bow River at Calgary         | 1911         |
| Oldman     | 05AD007     | Oldman River near Lethbridge | 1908         |
| Athabasca  | 07BE001     | Athabasca River at Athabasca | 1913         |

---

## Running Order

Run the notebooks in sequence on Google Colab.

1. **Data acquisition** (`01`): HYDAT daily discharge, ECCC daily weather, climate indices (PDO, ENSO, NAO, AO, AMO, PNA, SOI), ERA5 soil moisture (needs a free CDS account and token) and CAMELS-spat basin attributes.
2. **Topography** (`02`): SRTM DEM, watershed delineation with pysheds, hillshade maps and hypsometric curves.
3. **Feature engineering** (`03`): monthly and weekly feature matrices: lagged and rolling flow, weather and snow (lagged one step), climate-index lags, seasonal terms, soil-moisture components.
4. **Models** (`04`): Ridge, GP, LSTM and Transformer with expanding-window evaluation (each of the last 15 years in turn is the test year).
5. **Diagnostics** (`05`): melt-timing features, a flood-weighted Ridge and the stricter checks described above.

---

## Models

**Ridge regression.** `RidgeCV` (alphas from 10⁻³ to 10³) with standard scaling and interaction terms between weather features (rain on snow × snow depth, temperature spike × snow depth, degree days × precipitation).

**Gaussian process (GPyTorch).** Exact GP on 14 standardised input features, with a sum of four kernels: Matérn-3/2, periodic × Matérn-5/2, rational quadratic, and Matérn-1/2 with a short length scale. The code comments name them trend, annual, teleconnection and event kernels. Because the inputs are features rather than time, the length scales are in feature units, not months. Trained by maximising the marginal likelihood (Adam). Output: posterior predictive mean and 95% intervals.

**LSTM.** Two streams: a 90-day daily weather and flow sequence through a 2-layer LSTM (hidden size 128), and monthly features through a dense layer. Dropout 0.3, MC dropout for uncertainty, gradient clipping at 1.0.

**Transformer.** The same 90-day sequence through a 3-layer encoder (4 heads, d_model 64, pre-layer norm), plus a dense branch for monthly features. Huber loss, cosine learning-rate schedule, MC dropout.

---

## Evaluation Metrics

| Metric | Formula | Perfect | Reference |
|--------|---------|---------|----------|
| RMSE   | √(mean((obs−sim)²)) | 0 | |
| NSE    | 1 − Σ(obs−sim)² / Σ(obs−mean)² | 1 | 0 = predicting the mean |
| KGE    | 1 − √((r−1)² + (β−1)² + (γ−1)²) | 1 | |
| Skill  | 1 − RMSE_model / RMSE_clim | 1 | 0 = predicting the mean |

---

## Key Dependencies

```
torch>=2.0        gpytorch>=1.11    scikit-learn>=1.3
pandas>=2.0       numpy>=1.24       xarray>=2023
pysheds           rasterio          cartopy
cdsapi            matplotlib        seaborn
shap              einops            statsmodels
```
