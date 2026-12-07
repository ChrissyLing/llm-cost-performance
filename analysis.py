"""Compare GPQA accuracy and estimated inference costs."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "combined_benchmark_price_data.csv"
OUT = ROOT / "output"
CUTOFF = pd.Timestamp("2026-04-01")  # Latest snapshot in the pinned CSV.
REVISION = "5e04088c7c89ed5b3f82786a67802255835c6b60"
RENAME = {
    "Benchmark": "benchmark", "Model": "raw_model",
    "Release Date": "snapshot", "Benchmark Score": "score",
    "Benchmark Price USD": "cost", "Input Price USD/1M Tokens": "input_price",
    "Output Price USD/1M Tokens": "output_price", "Input Tokens": "input_tokens",
    "Output Tokens": "output_tokens", "Reasoning Tokens": "reasoning_tokens",
    "Reasoning In Output": "reasoning_in_output",
}


def load_data(path=DATA):
    """Read and clean the source CSV."""
    df = pd.read_csv(path).rename(columns=RENAME)
    df["snapshot"] = pd.to_datetime(df["snapshot"], format="%m/%d/%Y", errors="coerce")
    df["model"] = df["raw_model"].str.replace(r"\s+\d{2}/\d{2}/\d{4}$", "", regex=True)
    df["score"] = pd.to_numeric(df["score"].str.rstrip("%"), errors="coerce")
    for col in ["cost", "input_price", "output_price", "input_tokens",
                "output_tokens", "reasoning_tokens"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["benchmark"] = df["benchmark"].astype("category")
    df["reasoning_in_output"] = df["reasoning_in_output"].astype("boolean")
    df["invalid_reasoning"] = (
        df["reasoning_in_output"].fillna(False)
        & df["reasoning_tokens"].gt(df["output_tokens"])
    )
    df["valid"] = (
        df["score"].between(0, 100) & df["cost"].gt(0)
        & np.isfinite(df["cost"]) & df["snapshot"].notna()
        & df["model"].notna() & df["snapshot"].le(CUTOFF)
    )
    return df


def latest_configurations(df):
    """Keep the latest price for each benchmark and model configuration."""
    df = df.drop_duplicates().copy()
    if df.duplicated(["benchmark", "model", "snapshot"]).any():
        raise ValueError("Conflicting same-date observations require review")
    return (df.sort_values(["snapshot", "model"])
            .drop_duplicates(["benchmark", "model"], keep="last")
            .reset_index(drop=True))


def pareto_mask(df: pd.DataFrame) -> np.ndarray:
    """Find the cost-accuracy frontier, keeping exact ties."""
    costs = df["cost"].to_numpy(float)
    scores = df["score"].to_numpy(float)
    keep = []
    for cost, score in zip(costs, scores):
        dominates = ((costs <= cost) & (scores >= score)
                     & ((costs < cost) | (scores > score)))
        keep.append(not dominates.any())
    return np.asarray(keep, dtype=bool)


def select_under_budget(df: pd.DataFrame, budget: float) -> pd.Series | None:
    """Pick the highest score within budget; break ties by cost."""
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("Budget must be finite and nonnegative")
    eligible = df.loc[df["cost"] <= budget]
    if eligible.empty:
        return None
    return eligible.sort_values(["score", "cost", "model"],
                                ascending=[False, True, True]).iloc[0]


def spearman(df, x="cost", y="score"):
    """Calculate Spearman correlation using average ranks."""
    return float(df[x].rank().corr(df[y].rank()))


def summarize(df, scenario):
    frontier = pareto_mask(df)
    return {"scenario": scenario, "n": len(df), "frontier": int(frontier.sum()),
            "dominated": int((~frontier).sum()), "rho": spearman(df)}


def run():
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    raw = load_data()
    gpqa = raw.loc[raw["benchmark"].eq("GPQA-Diamond")].copy()
    latest = latest_configurations(gpqa.loc[gpqa["valid"]])
    # Filter after choosing the latest price, so older rows cannot replace bad ones.
    main = latest.loc[~latest["invalid_reasoning"]].copy()
    main["pareto"] = pareto_mask(main)
    main["age_months"] = ((CUTOFF.year - main["snapshot"].dt.year) * 12
                          + CUTOFF.month - main["snapshot"].dt.month)
    columns = ["model", "snapshot", "score", "cost", "input_price", "output_price",
               "reasoning_in_output", "pareto", "age_months"]
    main[columns].sort_values("cost").to_csv(OUT / "tables/gpqa_latest.csv", index=False)
    main.loc[main["pareto"], columns].sort_values("cost").to_csv(
        OUT / "tables/pareto_frontier.csv", index=False)
    latest.loc[latest["invalid_reasoning"]].to_csv(
        OUT / "tables/quarantined.csv", index=False)
    choices = []
    for budget in [0.1, 1, 10, 30]:
        row = select_under_budget(main, budget)
        if row is None:
            continue
        choices.append({"budget": budget, "model": row["model"],
                        "score": row["score"], "cost": row["cost"]})
    pd.DataFrame(choices).to_csv(OUT / "tables/budget_choices.csv", index=False)
    recent = main.loc[main["snapshot"].ge(pd.Timestamp("2025-04-01"))]
    sensitivity = pd.DataFrame([
        summarize(main, "Latest per configuration; quarantine inconsistency"),
        summarize(latest, "Include inconsistent record"),
        summarize(recent, "Restrict snapshot age to at most 12 months"),
    ])
    sensitivity.to_csv(OUT / "tables/sensitivity.csv", index=False)
    with_bad = latest.loc[pareto_mask(latest)]
    lost_frontier = main.loc[main["pareto"] & ~main["model"].isin(with_bad["model"])]
    lost_frontier[columns].to_csv(OUT / "tables/frontier_points_lost.csv", index=False)
    # Check whether lower token prices also mean a lower cost per run.
    inversions = []
    for _, a in main.iterrows():
        for _, b in main.iterrows():
            if (a["input_price"] <= b["input_price"]
                and a["output_price"] <= b["output_price"]
                and (a["input_price"] < b["input_price"]
                     or a["output_price"] < b["output_price"])
                and a["cost"] > b["cost"]):
                inversions.append({"cheaper_unit_model": a["model"],
                                   "comparison_model": b["model"],
                                   "run_cost_ratio": a["cost"] / b["cost"]})
    pd.DataFrame(inversions).to_csv(OUT / "tables/unit_price_reversals.csv", index=False)
    audit = {
        "data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "hf_revision": REVISION, "download_date": "2026-12-07",
        "analysis_cutoff": str(CUTOFF.date()), "raw_rows": len(raw),
        "benchmark_counts": {str(k): int(v) for k, v in raw.groupby(
            "benchmark", observed=True).size().items()},
        "gpqa_rows": len(gpqa), "gpqa_invalid_required_fields": int((~gpqa["valid"]).sum()),
        "gpqa_exact_duplicates": int(gpqa.duplicated().sum()),
        "latest_configurations": len(latest),
        "historical_snapshots_removed": len(gpqa) - len(latest),
        "quarantined_configurations": int(latest["invalid_reasoning"].sum()),
        "main": summarize(main, "main"),
        "former_frontier_points_dominated_by_flagged_record": len(lost_frontier),
        "min_snapshot": str(main["snapshot"].min().date()),
        "max_snapshot": str(main["snapshot"].max().date()),
        "median_snapshot_age_months": float(main["age_months"].median()),
        "output_unit_price_vs_run_price_rho": spearman(main, "output_price", "cost"),
        "unit_price_reversal_ordered_pairs": len(inversions),
        "budget_choices": choices,
        "sensitivity": sensitivity.to_dict(orient="records"),
    }
    (OUT / "results.json").write_text(json.dumps(audit, indent=2) + "\n")
    return raw, main, audit


if __name__ == "__main__":
    _, _, result = run()
    print(json.dumps(result, indent=2))
