# LLM cost-performance trade-offs

A Python analysis of historical GPQA-Diamond accuracy and estimated benchmark-run costs.
The question is simple: which model configuration gives the highest accuracy under a
fixed benchmark-run budget?
The two-page supplement defines the score and cost units, prints two real model
records, and explains the $1 budget choice in plain language.

![Historical GPQA cost-performance frontier](output/figures/supplement_plot.png)

[Two-page programming supplement](output/pdf/UChicago_Programming_Supplement_Lingyun_Zhu_LLM.pdf)
 · [Matching notebook](programming_supplement.ipynb)

## Results

The pinned CSV has 339 rows across three benchmarks. The GPQA subset has 166
observations. Keeping the latest observation per configuration leaves 115 rows;
excluding one internally inconsistent token record leaves 114.

- 14 configurations are on the cost-accuracy Pareto frontier.
- 100 configurations are dominated by an alternative with no higher cost and no lower score.
- Spearman correlation between cost and score is 0.766.
- Including the flagged row changes the frontier to 9 points: it enters the frontier
  and dominates 6 previously efficient configurations.
- Restricting price snapshot age to 12 months leaves 71 configurations and 13 frontier points.

These are historical source estimates from different snapshot dates, ending April 1,
2026. They are not current prices or production deployment recommendations.

## Run

Python 3.12 was used for the saved run. Run the commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python download_data.py
python analysis.py
MPLBACKEND=Agg python supplement_code.py
python plot.py
python build_supplement.py
python verify.py
```

`download_data.py` downloads a fixed dataset revision and checks its SHA-256.
The complete upstream CSV is not redistributed here.

## Files

| File | Purpose |
|---|---|
| `analysis.py` | Cleaning, Pareto function, budget selection, sensitivity analysis and CSV exports |
| `supplement_code.py` | Small, self-contained analysis script used for the PDF excerpts |
| `programming_supplement.ipynb` | The same five executable cells as the PDF, with saved outputs and figure |
| `plot.py` | Matplotlib chart, budget guides and label annotations |
| `analysis.ipynb` | Analysis notes and saved outputs |
| `build_supplement.py` | Notebook-style PDF with 9.3pt JetBrains Mono code, syntax colors and no page footer |
| `verify.py` | Algorithm edge cases, independent frontier check and PDF consistency |
| `SOURCE_NOTES.md` | Two upstream score spot-checks and the inconsistent record |
| `output/results.json` | Numerical results, source revision and checksum |
| `output/run_output.txt` | Actual printed output from the five supplement cells |
| `output/tables/` | Main sample, frontier, budget selections and sensitivity results |

The notebook's code cells were executed in sequence in a fresh Python namespace
using `build_notebook.py`; a Jupyter server was not used for that saved execution.
The notebook can also be run from the project folder in Jupyter or VS Code.
The PDF and `programming_supplement.ipynb` are generated from the `# %%` cells in
`supplement_code.py`. The PDF presents each cell next to its actual output. It
embeds JetBrains Mono Regular, distributed with its SIL Open Font License in
`assets/fonts/`. The unmodified font is included so the layout can be reproduced.
The visualization cell shows the scatterplot, frontier line and logarithmic axis
directly. `plot.finish_plot` adds model annotations, budget guides and tick formatting.

## Sources and limits

[The Price of Progress / econ_eval](https://huggingface.co/datasets/anonymous-noname/econ_eval)
combines [Epoch AI](https://epoch.ai/benchmarks) evaluations with historical
[Artificial Analysis](https://artificialanalysis.ai/) prices. Revision:
`5e04088c7c89ed5b3f82786a67802255835c6b60`.

The source card describes an anonymous submission; publication status is not assumed.
Two score spot-checks match Epoch's published values, as detailed in `SOURCE_NOTES.md`.
Historical prices, provider matching and full-run normalization have not been
independently reconstructed. Upstream price fields remain subject to their original
terms; the source card does not relicense them.

Model configurations share families. Scores have evaluation uncertainty, and the data
omit production latency, enterprise contracts, cache costs for GPQA and deployment
costs. The analysis is descriptive; it does not estimate causal effects.

AI assistance was used for code development, analysis checks and document layout.
