"""Draw the historical GPQA price-accuracy frontier."""
import matplotlib
if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from analysis import OUT, run


def make_plot(df):
    frontier = df.loc[df["pareto"]].sort_values("cost")
    dominated = df.loc[~df["pareto"]]
    fig, ax = plt.subplots(figsize=(7.4, 2.7))
    ax.scatter(dominated.cost, dominated.score, color="#A4B2C2", s=14)
    ax.plot(frontier.cost, frontier.score, "o-", color="#007F78")
    ax.set_xscale("log")
    finish_plot(ax, df, frontier)
    return fig


def finish_plot(ax, df, frontier):
    """Add model labels, budget guides and axis formatting."""
    ax.collections[0].set_label(f"Dominated ({len(df)-len(frontier)})")
    ax.lines[0].set(label=f"Efficient ({len(frontier)})", markersize=4, linewidth=1)
    ax.set(xlim=(0.003, 100), ylim=(0, 125),
           xlabel="Estimated USD per full GPQA-Diamond run (log scale)",
           ylabel="Accuracy (%)")
    for budget in [0.1, 1, 10, 30]:
        ax.axvline(budget, color="#BFCBD5", ls="--", lw=0.6, zorder=0)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x:g}"))
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.minorticks_off()
    ax.grid(axis="y", color="#E7EDF3", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8, colors="#526174", length=0)
    for spine in ax.spines.values():
        spine.set_color("#E7EDF3")
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
    labels = {
        "Llama 4 Maverick": (5, -16, "Llama 4 Maverick"),
        "Qwen3 235B A22B 2507 (Reasoning)": (-60, 18, "Qwen3 235B 2507"),
        "deepseek-reasoner": (-25, 16, "deepseek-reasoner"),
        "gpt-5.2-2025-12-11_high": (-62, 24, "GPT-5.2 (high)"),
        "gemini-3.1-pro-preview": (-10, 8, "Gemini 3.1 Pro preview"),
    }
    for _, row in frontier.iterrows():
        if row["model"] not in labels:
            continue
        dx, dy, name = labels[row["model"]]
        ax.annotate(name, (row["cost"], row["score"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=7, color="#172B45",
                    ha="right" if row["model"] == "gemini-3.1-pro-preview" else "left",
                    arrowprops={"arrowstyle": "-", "color": "#8091A2", "lw": 0.5})
    ax.legend(loc="upper left", fontsize=7, frameon=False, ncol=2)
    ax.figure.tight_layout(pad=1.0)


def save_plot(df):
    target = OUT / "figures"
    target.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        fig = make_plot(df)
        fig.savefig(target / "cost_performance.pdf")
        fig.savefig(target / "cost_performance.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    _, df, _ = run()
    save_plot(df)
