"""Cells used in the two-page programming supplement."""
# %% Load data
import numpy as np
import pandas as pd

raw = pd.read_csv("data/combined_benchmark_price_data.csv")
print(raw.shape)

# %% Clean GPQA observations
# Release Date is a price snapshot, not the model's release date.
df = raw.rename(columns={
    "Benchmark": "task", "Model": "model", "Release Date": "date",
    "Benchmark Score": "score", "Benchmark Price USD": "cost",
    "Reasoning In Output": "included", "Reasoning Tokens": "reason",
    "Output Tokens": "output"})
df = df.loc[df["task"] == "GPQA-Diamond"].copy()
df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y", errors="coerce")
df["score"] = pd.to_numeric(df["score"].str.rstrip("%"), errors="coerce")
for col in ["cost", "reason", "output"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df["included"] = df["included"].astype("boolean")
df["model"] = df["model"].str.replace(r"\s+\d{2}/\d{2}/\d{4}$", "", regex=True)
# April 1 is the last snapshot in this fixed source version.
valid = (df["score"].between(0, 100) & (df["cost"] > 0)
         & np.isfinite(df["cost"]) & (df["date"] <= "2026-04-01")
         & df["model"].notna())
df = df.loc[valid].drop_duplicates()
assert not df.duplicated(["model", "date"]).any()
df = df.sort_values("date").drop_duplicates("model", keep="last")
# Unknown flags stay missing; exclude only an explicit contradiction.
bad = df["included"].fillna(False) & (df["reason"] > df["output"])
df = df.loc[~bad].copy()
print(f"{len(df)} configurations; {bad.sum()} inconsistent row excluded")

# %% Pareto frontier
def pareto_mask(df: pd.DataFrame) -> np.ndarray:
    """Keep nondominated points, including exact cost-score ties."""
    costs = df["cost"].to_numpy()
    scores = df["score"].to_numpy()
    keep = []
    for cost, score in zip(costs, scores):
        dominated = ((costs <= cost) & (scores >= score)
                     & ((costs < cost) | (scores > score)))
        keep.append(not dominated.any())
    return np.array(keep, dtype=bool)

df["pareto"] = pareto_mask(df)
rho = df["cost"].rank().corr(df["score"].rank())
print(f"{df['pareto'].sum()} efficient configurations; rho = {rho:.3f}")

# %% Budget selection
def choose(df: pd.DataFrame, budget: float) -> pd.Series | None:
    """Highest score within budget; break ties by cost, then name."""
    options = df.loc[df["cost"] <= budget]
    if options.empty:
        return None
    return options.sort_values(["score", "cost", "model"],
                               ascending=[False, True, True]).iloc[0]

print("cap USD | model | run USD | accuracy %")
for cap in [0.1, 1, 10, 30]:
    best = choose(df, cap)
    if best is not None:
        print(cap, best.model, round(best.cost, 4), best.score)

# %% Visualization
import matplotlib.pyplot as plt
frontier = df.loc[df["pareto"]].sort_values("cost")
curve = pd.concat([frontier, frontier.iloc[[-1]].assign(cost=df.cost.max())])
fig, ax = plt.subplots(figsize=(7.2, 2.4))
df.plot.scatter("cost", "score", logx=True, ax=ax, color="0.7")
ax.step(curve.cost, curve.score, where="post", color="black")
ax.set(xlabel="USD per GPQA run", ylabel="Accuracy (%)")
plt.tight_layout()
plt.show()
