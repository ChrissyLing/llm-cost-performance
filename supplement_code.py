"""Cells used in the two-page programming supplement."""
# %% Load data
import numpy as np
import pandas as pd

raw = pd.read_csv("data/combined_benchmark_price_data.csv")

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
df["task"] = df["task"].astype("category")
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
print(df[["model", "score", "cost"]].head(2).round(4).to_string(index=False))

# %% Pareto frontier
def pareto_mask(df: pd.DataFrame) -> np.ndarray:
    """Keep nondominated points, including exact cost-score ties."""
    costs, scores = df["cost"].to_numpy(), df["score"].to_numpy()
    keep = []
    for cost, score in zip(costs, scores):
        dominated = ((costs <= cost) & (scores >= score)
                     & ((costs < cost) | (scores > score)))
        keep.append(not dominated.any())
    return np.array(keep, dtype=bool)

df["pareto"] = pareto_mask(df)
rho = df["cost"].rank().corr(df["score"].rank())
print(f"{df['pareto'].sum()} efficient configurations; Spearman rho = {rho:.3f}")

# %% Budget selection
def choose(df: pd.DataFrame, budget: float) -> pd.Series | None:
    """Highest score within budget; break ties by cost, then name."""
    options = df.loc[df["cost"] <= budget]
    if options.empty:
        return None
    return options.sort_values(["score", "cost", "model"],
                               ascending=[False, True, True]).iloc[0]

print(f"{'Cap $':<5} | {'Model':<28} | {'Run $':>8} | {'Score %':>7}")
for cap in [0.1, 1, 10, 30]:
    best = choose(df, cap)
    if best is not None:
        print(f"{cap:<5g} | {best['model']:<28} | "
              f"{best['cost']:>8.4f} | {best['score']:>7.2f}")

# %% Visualization
import matplotlib.pyplot as plt
from plot import finish_plot
frontier = df.loc[df["pareto"]].sort_values("cost")
dominated = df.loc[~df["pareto"]]
fig, ax = plt.subplots(figsize=(7.4, 2.7))
ax.scatter(dominated.cost, dominated.score, color="#A4B2C2", s=14)
ax.plot(frontier.cost, frontier.score, "o-", color="#007F78")
ax.set_xscale("log")
finish_plot(ax, df, frontier)  # Labels and budget guides: plot.py.
plt.show()
