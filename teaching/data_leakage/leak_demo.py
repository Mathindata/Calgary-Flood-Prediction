"""Video 2: The flood model that was too good to be true.

A MADE-UP river, not Alberta data. It copies the feature recipe from
notebook 03 of Calgary-Flood-Prediction, so anyone can see the leak
without downloading anything.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def nse(obs, sim):
    return 1 - np.sum((obs - sim) ** 2) / np.sum((obs - obs.mean()) ** 2)


def make_river(years=90, seed=1):
    """Monthly flow: a June peak, some memory, and a lot of weather luck."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1930-01-01", periods=12 * years, freq="MS")
    season = 4.2 + 0.9 * np.exp(-((idx.month.to_numpy() - 6) / 1.6) ** 2)
    wobble = np.zeros(len(idx))
    for t in range(1, len(idx)):
        wobble[t] = 0.5 * wobble[t - 1] + rng.normal(0, 0.25)
    return pd.Series(season + wobble, index=idx)      # log of flow


def features(q, shift):
    """shift=0 is the original recipe. shift=1 is the fix."""
    X = pd.DataFrame({f"lag{k}": q.shift(k) for k in (1, 2, 3, 6, 12)})
    X["roll3"] = q.rolling(3).mean().shift(shift)
    X["sin"] = np.sin(2 * np.pi * q.index.month / 12)
    X["cos"] = np.cos(2 * np.pi * q.index.month / 12)
    return X


def score(q, X):
    d = X.assign(y=q).dropna()
    train, test = d[d.index.year < 2000], d[d.index.year >= 2000]
    model = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-3, 3, 20)))
    model.fit(train.drop(columns="y"), train["y"])
    pred = model.predict(test.drop(columns="y"))
    raw = pd.Series(model[-1].coef_ / model[0].scale_, X.columns)
    return nse(np.exp(test["y"]), np.exp(pred)), raw


if __name__ == "__main__":
    a, b, c = 60, 120, 240                       # April, May, June
    mean3 = (a + b + c) / 3
    print(f"3 x {mean3:.0f} - {b} - {a} = {3 * mean3 - b - a:.0f}  (June itself)\n")

    q = make_river()
    for name, shift in (("Original recipe", 0), ("With .shift(1)", 1)):
        s, w = score(q, features(q, shift))
        print(f"{name}: test NSE = {s:.3f}")
        print("  weights:", w[["roll3", "lag1", "lag2"]].round(2).to_dict())

    d = pd.DataFrame({"y": q, "month": q.index.month})
    past = d[d.index.year < 2000].groupby("month")["y"].mean()
    test = d[d.index.year >= 2000]
    print(f"\nLast month copied:      {nse(np.exp(test.y), np.exp(q.shift(1)[test.index])):.3f}")
    print(f"Average for that month: {nse(np.exp(test.y), np.exp(test.month.map(past))):.3f}")

    # The learned rule, once the leak is gone: 3 x mean(last three) - lag1 - lag2
    ghost = 3 * q.rolling(3).mean().shift(1) - q.shift(1) - q.shift(2)
    print("\nLeaky rule on honest inputs equals the flow of 3 months ago:",
          np.allclose(ghost.dropna(), q.shift(3).dropna()))
