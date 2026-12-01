# How a Gaussian process learns

![How a Gaussian process learns](gp_how_it_learns.png)

A teaching figure: the same Gaussian process with no data, 3 observations and 12 observations.

**The data is a toy curve, not river data.** It is a smooth seasonal shape with one sharp peak, plus small noise. The seed is fixed, so `gp_how_it_learns.py` reproduces the figure exactly:

```
python gp_how_it_learns.py
```

Needs only `numpy` and `matplotlib`.

## What the figure shows

- **Prior (top).** Before any data, the model allows every smooth curve. The band is the same width everywhere.
- **3 observations (middle).** Every sample must pass near the points, so the band pinches there. Far from the points, nothing has changed.
- **12 observations (bottom).** The band is tight where points are dense and opens again in the gaps and past the last point.

## The kernel, and why it fits here

The kernel is the squared exponential,

k(x, x') = exp(−(x − x')² / (2ℓ²)), with ℓ = 0.07.

It says that the values at two points are strongly linked when the points are closer than about ℓ, and that the link fades smoothly with distance. Functions drawn from this prior are smooth, which matches the smooth toy curve. River flow has the same basic property: flow today is close to flow tomorrow.

## The math in one step

Treat the function values at the observed points X and at the plotting points X\* as one joint Gaussian. Conditioning on the observed y gives

- mean = K(X\*, X) [K(X, X) + σ²I]⁻¹ y
- covariance = K(X\*, X\*) − K(X\*, X) [K(X, X) + σ²I]⁻¹ K(X, X\*)

Each thin line in the figure is one draw from this posterior.

## How this relates to the forecasting models

The GP in `notebooks/04_models.ipynb` is a different model. Its inputs are 14 weather and climate features, not time, and its kernel is a sum of four kernels. This figure only shows the basic mechanism in one dimension.
