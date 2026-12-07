"""Generate a vector chart and a two-page PDF using ReportLab."""
import contextlib
import io
import runpy
import textwrap
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.lib.styles import ParagraphStyle
from analysis import ROOT, OUT, run
from plot import save_plot
from pypdf import PdfReader, PdfWriter, Transformation

NAVY = colors.HexColor("#172B45")
TEAL = colors.HexColor("#007F78")
GRAY = colors.HexColor("#526174")
LIGHT = colors.HexColor("#E7EDF3")
PAPER = colors.HexColor("#F5F8FB")


def para(c, text, x, top, width, size=9.2, leading=12.5, color=NAVY):
    style = ParagraphStyle("p", fontName="Helvetica", fontSize=size,
                           leading=leading, textColor=color)
    p = Paragraph(text, style)
    _, h = p.wrap(width, 1000)
    p.drawOn(c, x, top-h)
    return top-h


def heading(c, label, x, y, width=528):
    c.setFillColor(TEAL)
    c.setFont("Helvetica-Bold", 10)
    c.drawString(x, y, label)
    c.setStrokeColor(LIGHT)
    c.line(x, y-7, x+width, y-7)
    return y-20


def footer(c, page):
    c.setStrokeColor(LIGHT)
    c.line(42, 35, 570, 35)
    c.setFont("Helvetica", 7.5)
    c.setFillColor(GRAY)
    c.drawString(42, 22, "LINGYUN ZHU  |  PROGRAMMING SUPPLEMENT  |  PYTHON")
    c.drawRightString(570, 22, str(page)+" / 2")


def code_block(c, lines, top, size=7.5, leading=8.8):
    height = len(lines) * leading + 12
    c.setFillColor(PAPER)
    c.roundRect(38, top-height+4, 536, height, 4, fill=1, stroke=0)
    c.setFont("Courier", size)
    for line in lines:
        c.setFillColor(GRAY if line.lstrip().startswith("#") else NAVY)
        c.drawString(45, top-5, line)
        top -= leading
    return top-19


def build():
    _, df, results = run()
    save_plot(df)
    (OUT / "pdf").mkdir(parents=True, exist_ok=True)
    temp = ROOT / "tmp/pdfs"
    temp.mkdir(parents=True, exist_ok=True)
    base = temp / "supplement_base.pdf"
    pdf = OUT / "pdf/UChicago_Programming_Supplement_Lingyun_Zhu_LLM.pdf"
    c = canvas.Canvas(str(base), pagesize=(612, 792))
    c.setTitle("LLM Cost-Performance Trade-offs | Lingyun Zhu")
    c.setAuthor("Lingyun Zhu (AI-assisted project)")
    c.setFillColor(NAVY)
    c.setFont("Helvetica-Bold", 22)
    c.drawString(42, 746, "Beyond the Leaderboard")
    c.setFont("Helvetica", 10)
    c.drawString(42, 728, "Historical LLM cost-performance trade-offs | GPQA-Diamond")
    repo_file = ROOT / "repository_url.txt"
    repo_url = repo_file.read_text().strip() if repo_file.exists() else None
    top = 712
    if repo_url:
        top = para(c, f'<b>Code:</b> <link href="{repo_url}">{repo_url}</link>', 42, top, 528, 8.3, 10)-3
    top = para(c, "<b>Question.</b> Which configurations maximize GPQA accuracy within a run-price cap? "
               "166 observations yield 115 latest configurations; excluding one inconsistent row gives n = 114. "
               "Selected code below; aliases, conversions, and exports are in the full script.",
               42, top, 528, 8.7, 11)
    top = heading(c, "01  DATA PREPARATION AND MODEL SELECTION", 42, top-15)+6
    source = (ROOT / "supplement_code.py").read_text().splitlines()[1:]
    source = source[:next(i for i, line in enumerate(source) if line.startswith('print(f'))]
    alias_start = next(i for i, line in enumerate(source) if line.startswith('df = df.rename'))
    alias_end = next(i for i, line in enumerate(source[alias_start:], alias_start)
                     if line.endswith('})')) + 1
    source[alias_start:alias_end] = ['# Column aliases omitted from this excerpt.']
    convert = next(i for i, line in enumerate(source) if line.startswith('for col in'))
    del source[convert:convert+2]
    lines = []
    for line in source:
        if line or (lines and lines[-1]):
            lines.append(line)
    lines.remove('')
    top = code_block(c, lines, top, 7.5, 8.6)
    top = heading(c, "02  CORE PLOTTING LINES (MATPLOTLIB)", 42, top)+6
    plot_source = (ROOT / "plot.py").read_text().splitlines()
    a = next(i for i, line in enumerate(plot_source) if line.strip().startswith('frontier ='))
    b = next(i for i, line in enumerate(plot_source) if 'ax.axvline' in line)+1
    plot_lines = ['import matplotlib.pyplot as plt'] + textwrap.dedent('\n'.join(plot_source[a:b])).splitlines()
    top = code_block(c, plot_lines, top, 7.2, 8.2)
    top = heading(c, "03  OUTPUT FROM THE FULL SCRIPT", 42, top)+6
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        runpy.run_path(str(ROOT / "supplement_code.py"))
    (OUT / "run_output.txt").write_text(output.getvalue())
    top = code_block(c, output.getvalue().strip().splitlines(), top, 7.2, 8.2)
    if top + 11 < 43:  # Bottom of the output box must clear the footer.
        raise ValueError(f"Page 1 is too full: {top}")
    footer(c, 1)
    c.showPage()
    c.setFillColor(NAVY)
    c.setFont("Helvetica-Bold", 20)
    c.drawString(42, 746, "Results and Decision Boundaries")
    para(c, "Latest observed price per configuration by April 1, 2026 | n = 114", 42, 729, 528, 9, 12, GRAY)
    # The vector Matplotlib chart is merged into this space after saving.
    top = para(c, "<b>Figure 1.</b> Teal points are nondominated. Some nearby points overlap visually. "
               "Dashed lines mark the four budgets; the frontier line is a visual guide. Prices span "
               "April 2024 to April 2026, so this is a historical comparison, not a simultaneous market frontier.",
               42, 459, 528, 8.1, 10.7, GRAY)
    top = heading(c, "04  BUDGET-CONSTRAINED SELECTION", 42, top-16)
    rows = [["Run-price cap", "Selected configuration", "Est. run USD", "Accuracy"]]
    labels = {"gpt-5.2-2025-12-11_high": "GPT-5.2 (high)",
              "gemini-3.1-pro-preview": "Gemini 3.1 Pro preview"}
    for choice in results["budget_choices"]:
        rows.append([f"${choice['budget']:g}", labels.get(choice["model"], choice["model"]),
                     f"${choice['cost']:.4f}", f"{choice['score']:.2f}%"])
    table = Table(rows, colWidths=[88, 242, 106, 92], rowHeights=[20]*5)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), NAVY), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"), ("FONTNAME", (0,1), (-1,-1), "Helvetica"),
        ("FONTSIZE", (0,0), (-1,-1), 8.2), ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [PAPER, colors.white]),
        ("ALIGN", (2,0), (-1,-1), "RIGHT"),
    ]))
    table.wrap(528, 1000)
    table.drawOn(c, 42, top-100)
    top -= 119
    top = heading(c, "05  FINDINGS, SENSITIVITY, AND LIMITS", 42, top)
    top = para(c, "<b>Trade-off.</b> Cost and accuracy have Spearman rank correlation <b>0.766</b>. "
               "Yet 100 of 114 configurations (87.7%) are dominated: another configuration costs no more "
               "and scores at least as well, with one strict improvement. Exact cost-score ties remain "
               "efficient; a higher price alone does not establish efficiency.", 42, top, 528, 8.8, 11.4)
    top = para(c, "<b>Sensitivity.</b> Including the inconsistent GPT-5.2 medium row changes the frontier "
               "from 14 to 9: its reported price and score dominate six previous frontier points "
               "(14 + 1 - 6 = 9). Restricting snapshot age to 12 months gives n = 71, 13 frontier points, "
               "and rho = 0.787; including the flagged row gives rho = 0.748. Correlation is stable; "
               "exact frontier membership depends on data quality and time coverage.", 42, top-7, 528, 8.8, 11.4)
    top = para(c, "<b>Limits and provenance.</b> The secondary dataset links Epoch AI evaluations with "
               "Artificial Analysis price snapshots. Its card describes an anonymous submission; "
               "publication status is not assumed. Two score spot-checks match Epoch AI (see source notes). "
               "Run-cost normalization cannot be independently reconstructed from the CSV. Shared model "
               "families, score uncertainty, stale prices, and omitted cache, latency, and deployment costs "
               "limit interpretation. No causal claim or significance test is made.", 42, top-7, 528, 8.2, 10.7)
    top = para(c, '<b>Sources.</b> <link href="https://huggingface.co/datasets/anonymous-noname/econ_eval">'
               'The Price of Progress (econ_eval)</link>, revision 5e04088; '
               '<link href="https://epoch.ai/data-insights/self-reported-gpqa">Epoch AI</link>; '
               '<link href="https://artificialanalysis.ai/">Artificial Analysis</link>. '
               'Downloaded Dec. 7, 2026. AI assistance: code development, analysis checks, and layout.',
               42, top-8, 528, 7.5, 9.5, GRAY)
    if top < 43:
        raise ValueError(f"Page 2 is too full: {top}")
    footer(c, 2)
    c.save()
    reader = PdfReader(base)
    plot_page = PdfReader(OUT / "figures/cost_performance.pdf").pages[0]
    reader.pages[1].merge_transformed_page(plot_page, Transformation().translate(39, 470))
    writer = PdfWriter()
    writer.append_pages_from_reader(reader)
    writer.add_metadata({"/Title": "LLM Cost-Performance Trade-offs | Lingyun Zhu",
                         "/Author": "Lingyun Zhu (AI-assisted project)"})
    with pdf.open("wb") as stream:
        writer.write(stream)
    print(pdf.relative_to(ROOT))


if __name__ == "__main__":
    build()
