# Ridge Regression — Model Notes

## Performance metrics

### NSE — Nash-Sutcliffe Efficiency

```
NSE = 1 − Σ(obs − sim)² / Σ(obs − mean(obs))²
```

The reference is always predicting the long-term mean. The denominator
is the total variance of observed flow; the numerator is the unexplained
variance after fitting the model.

| Value | Meaning |
|---|---|
| 1.0 | Perfect prediction |
| 0.0 | Model equals the climatological mean — no skill |
| < 0 | The mean is literally a better predictor than the model |

**Sensitivity:** NSE is dominated by high-flow months. A single badly
predicted flood year can drop NSE by 0.05–0.10. This makes it a useful
operational metric (floods are what managers care about) but a harsh
judge of models that are otherwise reliable at moderate flows.

### KGE — Kling-Gupta Efficiency

```
KGE = 1 − √( (r−1)² + (β−1)² + (γ−1)² )

r = Pearson correlation coefficient   → timing accuracy
β = mean(sim) / mean(obs)             → volume bias
γ = std(sim)  / std(obs)              → variability ratio
```

KGE decomposes performance into three independent, diagnosable components.
This is its main advantage over NSE — when KGE is low you know *why*.

| Component | Perfect | < 1 means | > 1 means |
|---|---|---|---|
| r (timing) | 1.0 | Model predicts flow at wrong times | — |
| β (bias) | 1.0 | Model underestimates volume | Model overestimates |
| γ (variability) | 1.0 | Predictions too smooth — missing peaks | Predictions too spiky |

**Oldman weekly decomposition (current):**

| Component | Value | Diagnosis |
|---|---|---|
| r | 0.845 | Timing is the weakest link — melt onset varies 3–5 weeks/year |
| β | 1.052 | 5% volume overestimate — negligible |
| γ | 0.842 | Predictions too smooth — model averages out RoS spikes |

The γ = 0.842 gap is the remaining structural limitation of a linear model
on a rainfall-dominated basin. Ridge cannot produce sharper peaks without
either (a) daily-resolution sequence inputs (LSTM handles this), or (b)
explicit peak-event features with higher temporal resolution than weekly
met aggregates.

### Skill score

```
Skill = 1 − RMSE_model / RMSE_climatology
```

The most conservative metric. It measures added value over the simplest
possible baseline — always predicting the long-term monthly/weekly mean.

| Value | Meaning |
|---|---|
| 1.0 | Perfect |
| 0.0 | Model is exactly as good as predicting the mean |
| < 0 | The mean beats the model |

**Why Skill is lower than NSE for the same predictions:** NSE uses
variance as its denominator; Skill uses RMSE. They measure different
things. A model can have NSE = 0.90 and Skill = 0.65 simultaneously
— both are correct, they are not contradictory.

### Current results

**Monthly — all rivers (near-ceiling for a linear model):**

| River | NSE | KGE | Skill |
|---|---|---|---|
| Bow | 0.988 | 0.973 | 0.892 |
| Oldman | 0.984 | 0.924 | 0.873 |
| Athabasca | 0.977 | 0.921 | 0.848 |

**Weekly — seasonal sub-models:**

| River | NSE | KGE | Skill |
|---|---|---|---|
| Bow | 0.899 | 0.927 | 0.682 |
| Oldman | 0.714 | 0.773 | 0.465 |
| Athabasca | 0.901 | 0.932 | 0.685 |

Oldman weekly is the remaining gap. The melt-season (Apr–Jun) NSE = 0.620
drags the aggregate down. Baseflow (NSE=0.929) and rain (NSE=0.823) are
well-modelled. The melt-season problem is fundamentally a timing + dispersion
issue that a linear weekly model cannot fully solve — this is where the
LSTM (daily sequence input, 90-day window) is expected to outperform Ridge.

---

## Features used

### 1. Autoregressive flow lags

```
Q_log_lag1, lag2, lag3, lag6, lag12
Q_log_roll3_mean, roll6_mean, roll12_mean
Q_log_roll3_std,  roll6_std,  roll12_std
Q_anomaly, Q_std_anomaly
```

**Why:** Monthly streamflow is strongly autocorrelated (r ≈ 0.85–0.90
with lag-1). The basin has hydrological memory — snowpack releases
gradually, groundwater drains slowly. Lag-1 alone explains ~70–80% of
monthly variance. These features are by far the most important for Ridge,
explaining why it outperforms more complex models that use shorter
training windows.

**Importance rank:** #1 overall. `Q_log_lag1` is the single strongest
predictor in every fold of every river.

### 2. Meteorological features (lag-1 and lag-2)

All 27 monthly aggregates per river, each at lag-1 and lag-2 months:

**Temperature group:**
```
tmean, tmax_mean, tmax_max, tmin_mean
days_above_0c, days_above_5c, days_above_15c
DD0_cumul          ← cumulative degree-days above 0°C since Jan 1
spike_max          ← max 3-day warming vs prior 7-day mean
spike_days, freeze_thaw
```

**Precipitation group:**
```
precip_total, precip_max1d
heavy_rain_days    ← days with > 20 mm
wet_days, rain_total
precip_30d_end, precip_60d_end   ← antecedent moisture
```

**Snow group:**
```
snow_depth_mean, snow_depth_max
snow_depth_end     ← month-end snapshot (most predictive for next month)
snow_days, snowfall_total
```

**Event group:**
```
RoS_days           ← rain-on-snow event count
RoS_occurred       ← binary: any RoS this month
melt_proxy_sum     ← Σ(Tmean⁺ × snow_depth)
melt_proxy_max     ← single largest melt day
```

**Why `snow_depth_end` matters:** A snapshot at month-end predicts
next-month melt volume better than the monthly mean because it reflects
the actual water available at the start of the forecast period, not the
average during the prior month.

**Why `DD0_cumul` matters:** Accumulated melt energy since January 1
tells the model how far into the melt season the basin is. An April with
DD0_cumul = 400 has already melted much more snow than one with DD0_cumul = 150.

**Importance rank:** DD0_cumul, snow_depth_end, and melt_proxy_sum are
consistently in the top 10 features for spring–summer months. For
Oct–Mar (baseflow season) they are near-zero and the lag features dominate.

### 3. Melt-timing features (weekly only)

Added to fix the melt-season timing problem revealed by KGE decomposition:

```
days_since_melt_onset   ← days since first 3-consecutive-day warm streak
                           (Tmean > 2°C). Pre-onset = -1.
melt_frac_elapsed       ← DD0_cumul / peak_annual_DD0. Season progress 0→1.
rain_during_melt_mm     ← weekly mm of rain where Tmean>2°C AND snow>10cm.
                           Direct rain-on-snow intensity proxy.
```

**Why `rain_during_melt_mm` is different from `RoS_days`:**
`RoS_days` counts *occurrences* — a 1 mm rain event and a 40 mm rain event
both count as 1. `rain_during_melt_mm` captures *intensity* — the 40 mm
event generates 40× more runoff. The γ = 0.842 underdispersion is partly
caused by this distinction: the model knew rain fell but not how much,
so it predicted a moderate response every time.

**Observed improvement:** melt-season NSE 0.616 → 0.620 with these features.
The marginal gain is small because the fundamental problem (weekly temporal
resolution cannot resolve sub-week RoS event dynamics) requires daily inputs
— which the LSTM receives via its 90-day sequence encoder.

### 4. Explicit interaction terms

```
ix_RoS_x_snow      = RoS_days × snow_depth_end
ix_spike_x_snow    = spike_max × snow_depth_end
ix_DD0_x_precip    = DD0_cumul × precip_30d_end
ix_melt_sqrt       = sqrt(melt_proxy_sum)
ix_precip_sq       = (precip_total²) / 1000
ix_antecedent_snow = precip_30d_end × snow_depth_end
```

**Why products, not individual variables:**
Ridge is strictly linear — it cannot discover that `rain × snow` matters
more than either alone. We add the products as explicit columns and Ridge
fits a linear coefficient to each product.

**Physical justification of each term:**

`ix_RoS_x_snow`:
Rain-on-snow flood magnitude is multiplicative, not additive.
10 mm of rain on 0 cm of snow → moderate runoff limited by soil
infiltration. 10 mm of rain on 150 cm of snow → the snowpack is
impermeable; all rain plus melt routes directly to the channel.
The product correctly captures this: 0 × 10 = 0 vs 150 × 10 = 1500.
This is the dominant mechanism behind the June 2013 Calgary flood
(3 days of 50–100 mm rain on a 120–150% normal late-season snowpack).

`ix_spike_x_snow`:
A 10°C temperature spike melts much more snow if the pack is 150 cm deep
than if it is 10 cm deep. The product encodes this multiplicative response.

`ix_DD0_x_precip`:
High accumulated melt energy combined with high antecedent precipitation
produces the most sustained high-flow periods — snowmelt is supplemented
by a saturated soil that cannot absorb additional rainfall.

`ix_melt_sqrt`:
Melt rate increases nonlinearly with temperature but then saturates when
the snowpack is nearly depleted. Square root transformation gives Ridge
a concave basis function that approximates this saturation behaviour.

`ix_precip_sq`:
Runoff generation is convex — doubling precipitation more than doubles
runoff because the second increment falls on already-wet soil with lower
infiltration capacity. The squared term gives Ridge a convex basis function.

### 5. Climate indices (lag 1, 3, 6 months)

```
PDO, PNA, NAO, AO, SOI, AMO, NINO34, NINO3, NINO4
→ 9 indices × 3 lags = 27 columns
```

**Why:** Large-scale atmospheric patterns modulate Alberta precipitation
and temperature at seasonal timescales. PDO (Pacific Decadal Oscillation)
in negative phase is associated with above-normal snowpack in the Canadian
Rockies. ENSO (NINO3/4) affects Alberta winter precipitation with 1–3
month lag. These indices provide predictability beyond the met station record.

**Importance:** Generally lower than met features for monthly prediction
(climate indices explain 5–15% of variance vs 70–80% for lag-1 flow).
Their contribution grows at longer lead times where met features lose
predictive power.

### 6. Temporal encoding

```
sin_month, cos_month           ← cyclical month (no Dec→Jan discontinuity)
fourier_sin_1..4               ← harmonics of the annual cycle
fourier_cos_1..4
year                           ← long-term trend
```

**Why sin/cos instead of month number:**
Month 1 (January) and month 12 (December) are adjacent in the annual
cycle but far apart numerically (1 vs 12). `sin(2π×month/12)` and
`cos(2π×month/12)` map months onto a circle where December and January
are neighbours. This is especially important for features that straddle
the year boundary (e.g. baseflow in Oct–Mar spans two calendar years).

**Why Fourier harmonics:**
`sin(2πkt/12)` for k = 1,2,3,4 gives Ridge a flexible periodic basis
that can represent any smooth annual cycle without assuming a specific
functional form. Together these 8 columns approximate the deterministic
seasonal component — the part of flow that is predictable from calendar
position alone.

---

## Why Ridge works well on this data

### 1. Monthly averaging removes the hard nonlinearities

At daily resolution, infiltration thresholds, channel routing delays, and
saturation-excess runoff are highly nonlinear. Monthly averaging smooths
these out. The relationship between monthly SWE anomaly and monthly runoff
volume is approximately linear in log-space — which is exactly what Ridge
with log-transformed targets fits.

### 2. The physics are encoded in the features

Rather than asking Ridge to discover that temperature × snow matters, we
built that product (`ix_spike_x_snow`) as an explicit feature. Rather than
asking it to discover seasonality, we gave it `sin_month` and Fourier harmonics.
When the features correctly encode the physical mechanisms, a linear model
over those features is sufficient.

This is the classical operational hydrology approach — water agencies have
predicted spring runoff with linear regression on SWE since the 1930s. Ridge
is the modern multi-predictor version of those regressions, with regularisation
to handle collinear predictors and cross-validated alpha selection.

### 3. The training set spans over a century

Bow River flow records begin in 1911. With 70–100+ years of monthly data,
Ridge has seen many climate cycles, El Niño/La Niña states, wet and dry
decades, and multiple major floods. Ridge with L2 regularisation is
extremely stable with large n — it does not overfit, produces a
closed-form solution in milliseconds, and its predictions are fully
interpretable (each feature has a single coefficient).

The LSTM and Transformer use only post-1950 data (where daily met exists)
and train on smaller per-fold windows. This is the primary reason Ridge
outperforms them on NSE despite being a simpler model.

### 4. Autocorrelation is the dominant signal, and Ridge handles it perfectly

Alberta rivers have strong monthly persistence: r(lag-1) ≈ 0.85–0.90.
Ridge fits a coefficient to `Q_log_lag1` and this single feature carries
most of the predictive power. A regularised linear model is the optimal
estimator for this type of persistent time series — it is analytically
equivalent to an AR(1) model on the residuals.

### 5. ElasticNetCV provides automatic feature selection

The update replaced pure RidgeCV with a competition between RidgeCV and
ElasticNetCV per fold. ElasticNet's L1 component zeros irrelevant features
(e.g. climate indices that are not currently teleconnected to Alberta
precipitation). This reduces the effective model complexity and prevents
Ridge from retaining near-zero coefficients on noisy columns.

---

## Why the melt-timing features did not help much (+0.004 NSE)

The three new features (`days_since_melt_onset`, `melt_frac_elapsed`,
`rain_during_melt_mm`) are physically correct but they cannot fix the
fundamental constraint: **weekly temporal resolution cannot resolve
sub-week rain-on-snow dynamics.**

A major RoS event lasts 1–3 days. Its full flow response (onset → peak →
recession) plays out over 4–10 days. Both the event and the response fit
entirely within one calendar week. A weekly model sees "this week had X mm
of rain on snow" but cannot see whether it happened on Monday (7 days to
respond) or Saturday (2 days to respond). The resulting flow prediction is
always the average of these possibilities — which is the definition of
underdispersion (γ < 1).

**The correct solution:** The LSTM receives a 90-day window of *daily*
met and flow data before each prediction. It can learn "rain fell 5 days
ago → flow peaks in 3 more days" directly from the temporal pattern in
the sequence. This is the structural advantage of the sequence model over
any feature-engineered weekly Ridge, regardless of how good the features are.

Expect the LSTM melt-season NSE for Oldman to reach 0.70–0.80 where
Ridge plateaus at ~0.62, purely from the higher temporal resolution.
