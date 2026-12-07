"""GPQA accuracy and cost comparison."""
from pathlib import Path
import numpy as np
import pandas as pd

data_path = Path(__file__).parent / "data/combined_benchmark_price_data.csv"
df = pd.read_csv(data_path)
df = df.rename(columns={
    "Benchmark": "task", "Model": "model", "Release Date": "date",
    "Benchmark Score": "score", "Benchmark Price USD": "cost",
    "Reasoning In Output": "included", "Reasoning Tokens": "reason",
    "Output Tokens": "output"})
# Release Date is the price snapshot date in this dataset.
df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y", errors="coerce")
df["score"] = pd.to_numeric(df["score"].str.rstrip("%"), errors="coerce")
for col in ["cost", "reason", "output"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df["task"] = df["task"].astype("category")
df["included"] = df["included"].astype("boolean")
df["model"] = df["model"].str.replace(r"\s+\d{2}/\d{2}/\d{4}$", "", regex=True)
# April 1 is the latest snapshot in the pinned CSV.
valid = ((df["task"] == "GPQA-Diamond") & df["score"].between(0, 100)
         & (df["cost"] > 0) & np.isfinite(df["cost"])
         & (df["date"] <= "2026-04-01") & df["model"].notna())
df = df.loc[valid].drop_duplicates()
assert not df.duplicated(["model", "date"]).any()
df = df.sort_values("date").drop_duplicates("model", keep="last")
# Keep missing flags unknown; only an explicit True can trigger exclusion.
bad = df["included"].fillna(False) & (df["reason"] > df["output"])
df = df.loc[~bad].copy()


def pareto_mask(df: pd.DataFrame) -> np.ndarray:
    """Keep nondominated points, including exact cost-score ties."""
    costs = df["cost"].to_numpy()
    scores = df["score"].to_numpy()
    keep = []
    for cost, score in zip(costs, scores):
        dominated = ((costs <= cost) & (scores >= score)
                     & ((costs < cost) | (scores > score)))
        keep.append(not dominated.any())
    return np.array(keep)


def choose(df: pd.DataFrame, budget: float) -> pd.Series | None:
    """Choose the highest score within budget, then the lower cost."""
    options = df.loc[df["cost"] <= budget]
    if options.empty:
        return None
    return options.sort_values(["score", "cost", "model"],
                               ascending=[False, True, True]).iloc[0]


df["pareto"] = pareto_mask(df)
rho = df["cost"].rank().corr(df["score"].rank())  # Spearman correlation
print(f"n={len(df)}, frontier={df['pareto'].sum()}, rho={rho:.3f}")
for budget in [0.1, 1, 10, 30]:
    best = choose(df, budget)
    if best is None:
        continue
    print(budget, best["model"], round(best["cost"], 4), best["score"])
