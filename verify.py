"""Check decision logic, compact-code parity, source provenance, and PDF output."""
import contextlib
import hashlib
import io
import os
import runpy
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pypdf import PdfReader
from analysis import DATA, ROOT, OUT, pareto_mask, select_under_budget, run
from download_data import EXPECTED


def verify():
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == EXPECTED
    fixture = pd.DataFrame({"model": list("abcdefg"),
                            "cost": [1, 1, 1, 2, 3, 4, 2],
                            "score": [40, 50, 50, 60, 55, 65, 50]})
    assert pareto_mask(fixture).tolist() == [False, True, True, True, False, True, False]
    assert pareto_mask(fixture.iloc[:0]).size == 0
    assert select_under_budget(fixture, 0.99) is None
    assert select_under_budget(fixture, 1)["model"] == "b"
    assert select_under_budget(fixture, 2)["model"] == "d"
    for bad_budget in [-1, np.nan, np.inf]:
        try:
            select_under_budget(fixture, bad_budget)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid budget was accepted")
    raw, d, r = run()
    assert (len(raw), len(d), int(d["pareto"].sum())) == (339, 114, 14)
    assert r["former_frontier_points_dominated_by_flagged_record"] == 6
    assert str(raw["snapshot"].max().date()) == r["analysis_cutoff"]
    # Independent grouped/sorted verification: within a price tier retain the
    # highest score only if it strictly beats every cheaper tier. Ties survive.
    best_lower = -np.inf
    efficient_names = set()
    for _, group in d.groupby("cost", sort=True):
        best_here = group["score"].max()
        if best_here > best_lower:
            efficient_names.update(group.loc[group["score"].eq(best_here), "model"])
        best_lower = max(best_lower, best_here)
    assert efficient_names == set(d.loc[d["pareto"], "model"])
    scores = [select_under_budget(d, cap)["score"] for cap in sorted(d["cost"].unique())]
    assert np.all(np.diff(scores) >= 0)
    old_cwd = os.getcwd()
    try:
        os.chdir(ROOT)
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive.*")
            compact = runpy.run_path(str(ROOT / "supplement_code.py"))
    finally:
        plt.close("all")
        os.chdir(old_cwd)
    short = compact["df"].sort_values("model").reset_index(drop=True)
    # Check the function printed in the supplement on the same edge cases.
    assert compact["pareto_mask"](fixture).tolist() == pareto_mask(fixture).tolist()
    assert compact["pareto_mask"](fixture.iloc[:0]).size == 0
    full = d.sort_values("model").reset_index(drop=True)
    assert short["model"].equals(full["model"])
    assert np.array_equal(short["pareto"], full["pareto"])
    assert np.allclose(short["cost"], full["cost"])
    assert str(short["task"].dtype) == "category"
    assert compact["choose"](short, 0) is None
    assert abs(compact["rho"] - r["main"]["rho"]) < 1e-12
    pdf = OUT / "pdf/UChicago_Programming_Supplement_Lingyun_Zhu_LLM.pdf"
    reader = PdfReader(pdf)
    assert len(reader.pages) == 2
    text = "\n".join(page.extract_text() for page in reader.pages)
    for expected in ["Spearman rho = 0.766", "114", "14",
                     "AI assistance: code development, analysis checks, and layout."]:
        assert expected in text, expected
    for expected in ['sort_values("date")', 'pd.Series | None',
                     'import matplotlib.pyplot as plt', 'best = choose(df, cap)',
                     'ax.scatter', 'ax.plot', 'ax.set_xscale("log")',
                     "best['model']", '14 + 1 - 6 = 9', 'n = 71', '0.748', '0.787']:
        assert expected in text, expected
    assert (OUT / "run_output.txt").read_text().count("\n") == 10
    prose = " ".join(text.split())
    for expected in ["historical GPQA-Diamond benchmark-run budget", "science-question accuracy",
                     "At a $1 cap per benchmark run", "highest-scoring option within budget"]:
        assert expected in prose, expected
    for name in compact["df"].head(2)["model"]:
        assert name in text, name
    rows = (OUT / "run_output.txt").read_text().splitlines()[-5:]
    positions = [[i for i, char in enumerate(row) if char == "|"] for row in rows]
    assert all(p == positions[0] for p in positions)
    figure = compact["fig"]
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    hundred = next(t for t in figure.axes[0].get_xticklabels() if t.get_text() == "$100")
    assert hundred.get_window_extent(renderer).x1 < figure.bbox.x1-2
    budget_text = text.split("Budget selection", 1)[1].split("At a $1 cap", 1)[0]
    for label in ["Llama 4 Maverick", "deepseek-reasoner",
                  "gpt-5.2-2025-12-11_high", "gemini-3.1-pro-preview"]:
        assert budget_text.count(label) == 1, label
    assert "Beyond the Leaderboard" not in text
    assert "PROGRAMMING SUPPLEMENT  |  PYTHON" not in text
    assert "1 / 2" not in text and "2 / 2" not in text
    code_sizes = []
    def inspect_font(text, cm, tm, font, size):
        if text.strip() and font and "JetBrainsMono" in str(font.get("/BaseFont", "")):
            code_sizes.append(size)
    for page in reader.pages:
        page.extract_text(visitor_text=inspect_font)
    assert code_sizes and all(9 <= size <= 10 for size in code_sizes)
    print("PASS: source hash; Pareto ties/dominance; budget boundaries; independent frontier check;")
    print("      budget monotonicity; full/printed code parity; two-page PDF and numerical consistency.")


if __name__ == "__main__":
    verify()
