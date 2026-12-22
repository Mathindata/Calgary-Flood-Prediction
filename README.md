# Alberta Streamflow Forecasting
**Bow · Oldman · Athabasca Rivers**

Monthly and weekly discharge forecasts for three Alberta rivers from 100+ years of hydrometric, weather, climate-index, soil-moisture and terrain data. Evaluated models: Ridge regression (monthly and weekly) and a Gaussian process (monthly). Code for an LSTM and a Transformer is included, but they have not been evaluated yet.

> **Status (December 2026).** The first results looked close to perfect because of **target leakage**: some flow features included the month being predicted. The features are fixed and the Ridge and GP models were rerun. The scores below are the new ones. The old ones are kept in `outputs/tables/leaky/`.
>
> For a short, runnable explanation of the problem and the fix, see [`teaching/data_leakage`](teaching/data_leakage/data_leakage_demo.ipynb).

---

## Results after the fix

One month ahead, for the last 15 years, each year predicted from the years before it (NSE: 1 is perfect, 0 is as good as the overall mean).

| River | Ridge, before the fix | **Ridge, after the fix** | Gaussian process | Usual flow for the month | Copy last month |
|---|---|---|---|---|---|
| Bow | 0.988 | **0.790** | 0.342 | 0.724 | 0.264 |
| Oldman | 0.984 | **0.774** | 0.013 | 0.154 | 0.256 |
| Athabasca | 0.977 | **0.805** | 0.539 | 0.758 | 0.480 |

*"Usual flow for the month" is the average of the same calendar month over all earlier years. It is the baseline that matters on a seasonal river.*

- **Oldman:** a clear gain. Ridge removes 73% of the squared error of the calendar average, and beats it in 12 of 15 years.
- **Bow and Athabasca:** a small gain. Ridge removes 24% and 19% of the squared error, but beats the calendar average in only 8 and 9 of the 15 years. On the Athabasca, most of the gain comes from one year, 2020.
- **Without flow features**, Ridge scores 0.753, 0.323 and 0.686. On the Athabasca that is below the calendar average.
- **Weekly Ridge** scores 0.794 (Bow), 0.639 (Oldman) and 0.835 (Athabasca). A weekly calendar baseline has not been computed.
- **Gaussian process:** worse than the calendar average on all three rivers. Its old scores were also affected by the leak, because `Q_anomaly` was one of its inputs. Its 95% bands do contain about the right share of the observed months: 98.9%, 95.0% and 96.1%.

---

## What went wrong, and how it was found

**What looked wrong.** Trained on 2005 onward and tested on earlier years, the first Ridge model scored NSE = 1.000 in several decades. Real monthly forecasts of river flow are not that good.

**The cause.** In `03_feature_engineering.ipynb`, the rolling means and standard deviations of flow, and the flow anomalies, were computed without a one-step shift. The value for month *t* contained the flow of month *t*. For example, `Q_log_roll3` is the mean of months *t*, *t−1* and *t−2*, so

3 × `Q_log_roll3` − `Q_log_lag1` − `Q_log_lag2` = the target.

The model found exactly this combination (Bow: +1.29, −0.50, −0.50 on standardised inputs).

**The test that exposed it.** In a recursive forecast, the flow features are built from the model's own earlier predictions. Here Ridge is trained on 2005 onward and run over the years before 2005, with the weather features taken from the record:

| River | Recursive NSE, leaky | Recursive NSE, fixed | One-step NSE, fixed | Test months |
|---|---|---|---|---|
| Bow | −0.552 | **0.566** | 0.712 | 1,102 |
| Oldman | −5.003 | **0.266** | 0.567 | 1,001 |
| Athabasca | −2.834 | **0.569** | 0.715 | 919 |

**What was changed**

1. Rolling and anomaly features are shifted by one step, monthly and weekly (notebook 03). A check in the notebook stops the run if the 3-month mean contains the target month.
2. "Normal" values used in the anomalies come from earlier years only (notebook 03).
3. The weekly feature `melt_frac_elapsed` divided by the total of the same year, which is only known in December. It now uses earlier years (notebook 05).
4. Weekly 90-day sequences for the LSTM and Transformer ended inside the target week. They now end the week before (notebook 03).
5. The recursive test rebuilds all flow features from predictions. Before, it rebuilt only some of them (notebook 05).
6. In the tests that move between eras, inputs are held inside the range seen in training. The weather record changes: the Athabasca file has almost no snow depth before 2005. Without this step, the forward test on the Athabasca gives NSE = −301 instead of 0.816, and the recursive test cannot be completed.

Because of points 5 and 6, the two recursive columns differ by more than the feature fix alone.

---

## Limits

- **This is not a flood warning model.** It predicts monthly and weekly averages. For June 2013 on the Bow it predicts 221 m³/s against 410 observed (−46%). See `outputs/tables/ridge_flood_peaks.csv`.
- **The weather records have large gaps**, especially on the Bow, where about half of the days since 1950 are missing. Gaps are filled with the training median.
- **Errors are still linked in time** on the Oldman and the Athabasca (lag-1 autocorrelation 0.39 and 0.31), so the model is missing some structure there.
- **Model choice is simple.** Ridge or ElasticNet is picked by training error, not by a validation set.

## Next steps

1. Run the LSTM and Transformer on a GPU. Three problems in their code are fixed: saved dates that could not be read back, months dropped for any missing weather value, and a crash after training. Each was tested with a single short training pass, not a full run.
2. Compute a weekly calendar baseline.
3. Check the GP inputs: they are chosen by variance, which leaves out the lagged flows.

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
│   ├── figures/                      ← Figures from notebooks 03 and 05 (leaky/: before the fix)
│   └── tables/                       ← Results from notebooks 04 and 05 as CSV (leaky/: before the fix)
├── teaching/
│   ├── data_leakage/                 ← The leak and the fix, step by step (runnable, made-up river)
│   └── gp_intuition/                 ← "How a Gaussian process learns" figure + script (toy data)
└── ridge_model_notes.md              ← Notes on metrics and the Ridge model
```

Raw and processed data are kept out of version control, on Google Drive at `MyDrive/alberta_streamflow/`.

**State of the saved runs.** Saved text outputs in notebooks 04 and 05 are from the rerun in December 2026: Ridge monthly and weekly, GP monthly. They were run outside Colab on a copy of the same Drive data. The weekly GP, the LSTM and the Transformer were not run.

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

**Gaussian process (GPyTorch).** Exact GP on 14 standardised input features (the 7 weather features and the 7 other features with the largest variance), with a sum of four kernels: Matérn-3/2, periodic × Matérn-5/2, rational quadratic, and Matérn-1/2 with a short length scale. The code comments name them trend, annual, teleconnection and event kernels. Because the inputs are features rather than time, the length scales are in feature units, not months. Trained by maximising the marginal likelihood (Adam). Output: posterior predictive mean and 95% intervals.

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
