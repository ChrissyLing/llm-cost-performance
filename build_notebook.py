"""Build the notebook and save the output of each code cell."""
from pathlib import Path
import contextlib
import io
import json
import os
import uuid
from analysis import ROOT


def cell(kind, source):
    c = {"cell_type": kind, "id": uuid.uuid4().hex[:8], "metadata": {},
         "source": source.strip().splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def build():
    path = ROOT / "analysis.ipynb"
    notebook = json.loads(path.read_text())
    cells = [
        cell("markdown", """# Beyond the Leaderboard: LLM Cost-Performance Trade-offs

**Question:** Which configurations offer the highest GPQA-Diamond accuracy under a historical benchmark-run price cap?

This analysis uses published GPQA scores and historical run-price estimates. Each configuration is represented by its latest price observation through April 1, 2026. The goal is to compare accuracy under different budgets.

The results are checked against two choices in data cleaning: whether to exclude an inconsistent token record, and whether to keep older price snapshots."""),
        cell("code", """import pandas as pd
from analysis import load_data, latest_configurations, pareto_mask, select_under_budget, spearman, run
raw = load_data()
print('Source rows:', len(raw))
print(raw.groupby('benchmark', observed=True).size().to_string())
print(raw[['benchmark', 'snapshot', 'score', 'reasoning_in_output']].dtypes.to_string())"""),
        cell("markdown", """## 1. Prepare the GPQA data

`Release Date` means **price snapshot date** in the source card. The trailing MM/DD/YYYY suffix is removed from names; embedded version dates, provider prefixes, and reasoning-budget labels are retained. Different reasoning budgets are kept as separate configurations.

Missing reasoning flags remain nullable booleans. A missing flag is not evidence of no reasoning. The inconsistency flag only tests an explicit `True` against observed token counts. The source's full-run cost estimates are inherited: run-normalization denominators are not provided, so reconstructing exact costs from token columns would introduce unverifiable assumptions."""),
        cell("code", """gpqa = raw.loc[raw['benchmark'].eq('GPQA-Diamond')].copy()
latest = latest_configurations(gpqa.loc[gpqa['valid']])
quarantined = latest.loc[latest['invalid_reasoning']]
df = latest.loc[~latest['invalid_reasoning']].copy()
print(f'GPQA rows: {len(gpqa)} -> latest: {len(latest)} -> main: {len(df)}')
print(quarantined[['model', 'output_tokens', 'reasoning_tokens', 'reasoning_in_output']].to_string(index=False))"""),
        cell("markdown", """## 2. Identify the Pareto frontier

A configuration is dominated if another costs no more and scores at least as well, with one strict improvement. The function checks each point against the other observations. Exact ties stay on the frontier."""),
        cell("code", """df['pareto'] = pareto_mask(df)
rho = spearman(df)
print(f'n={len(df)}, frontier={df.pareto.sum()}, dominated={(~df.pareto).sum()}, rho={rho:.6f}')
print(df.loc[df.pareto, ['model', 'cost', 'score']].sort_values('cost').to_string(index=False))"""),
        cell("markdown", """## 3. Select under a budget

For each budget, choose the highest-scoring configuration that fits. Break score ties by cost, then by name. All prices below refer to **one complete GPQA-Diamond run** under the source dataset's cost estimates."""),
        cell("code", """for cap in [0.1, 1, 10, 30]:
    best = select_under_budget(df, cap)
    if best is None:
        continue
    print(f'Cap ${cap:g}: {best.model}; run ${best.cost:.4f}; accuracy {best.score:.2f}%')
print('Below cheapest observed price:', select_under_budget(df, 0))"""),
        cell("markdown", """## 4. Sensitivity and visualization

The primary frontier excludes a GPT-5.2 medium row whose reasoning-token count exceeds output tokens despite an explicit inclusion flag. Including it is a meaningful stress test, not an alternative corrected value. A second test removes snapshots more than 12 months old. Prices from different historical dates are still not simultaneous quotes.

The figure uses a logarithmic price axis to preserve visibility of both cheap and expensive configurations. Connecting frontier points is a visual guide, not interpolation between purchasable models."""),
        cell("code", """_, main, results = run()
print(pd.DataFrame(results['sensitivity']).to_string(index=False))
print('Snapshot range:', results['min_snapshot'], 'to', results['max_snapshot'])
print('Median snapshot age (months):', results['median_snapshot_age_months'])
print('Former frontier points dominated by the flagged row:', results['former_frontier_points_dominated_by_flagged_record'])
from build_supplement import build
build()"""),
        cell("markdown", """![Cost-performance frontier](output/figures/cost_performance.png)

## 5. Interpretation and limits

Cost and accuracy rank together positively (rho ≈ 0.766), but 100/114 configurations are dominated. The existence of a positive trade-off does not imply that a more expensive configuration is efficient. Including the inconsistent record reduces frontier points from 14 to 9; exact membership therefore depends on source quality. The 12-month restriction leaves 71 configurations and 13 frontier points.

Shared model families violate an independent-observation interpretation, so no significance test or causal explanation is offered. The dataset omits latency, enterprise contracts, self-hosting costs and, for GPQA, cache cost. Run-count normalization cannot be independently verified from the CSV. Published scores have evaluation uncertainty that is not represented by this deterministic frontier. New prices or corrected observations can change selections.

## Sources and provenance

- [The Price of Progress / econ_eval](https://huggingface.co/datasets/anonymous-noname/econ_eval), pinned revision `5e04088c7c89ed5b3f82786a67802255835c6b60`.
- [Epoch AI LLM Benchmarking Hub](https://epoch.ai/data/llm-benchmarking-hub), upstream scores and token usage.
- [Artificial Analysis](https://artificialanalysis.ai/), upstream historical token prices.

The source card describes an anonymized submission; no publication status is assumed. Author-created portions are labeled CC BY 4.0; upstream pricing terms remain applicable. Do not assume the complete CSV can be republished under that license. See `README.md` for rerun instructions and `output/results.json` for the source checksum. AI assistance was used for code, validation and presentation."""),
    ]
    namespace = {"__name__": "__notebook__"}
    old_cwd = Path.cwd()
    count = 0
    try:
        os.chdir(ROOT)
        for c in cells:
            if c["cell_type"] != "code":
                continue
            count += 1
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                exec(compile("".join(c["source"]), f"notebook-cell-{count}", "exec"), namespace)
            c["execution_count"] = count
            c["outputs"] = [{"output_type": "stream", "name": "stdout",
                             "text": buffer.getvalue().splitlines(keepends=True)}]
    finally:
        os.chdir(old_cwd)
    notebook["cells"] = cells
    notebook["metadata"]["execution"] = {"method": "Sequential Python execution in fresh namespace",
                                         "code_cells_executed": count}
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+"\n")
    print(f"Executed and saved {count} code cells: {path}")


if __name__ == "__main__":
    build()
