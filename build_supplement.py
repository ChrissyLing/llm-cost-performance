"""Build a two-page PDF from executable notebook cells."""
import contextlib
import io
import json
import keyword
import os
import tokenize
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pypdf import PdfReader, PdfWriter, Transformation
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

from analysis import ROOT, OUT

CODE_SIZE = 9.3
CODE_LEADING = 11.8
CODE_X = 79
RIGHT = 577
FONT = "JetBrainsMono"
INTRO = ("Under a historical GPQA-Diamond benchmark-run budget, which LLM configuration "
         "offers the highest accuracy? Scores are science-question accuracy (%); "
         "costs are estimated USD per full benchmark run.")


def read_cells():
    source = (ROOT / "supplement_code.py").read_text()
    cells = []
    for section in source.split("# %% ")[1:]:
        title, code = section.split("\n", 1)
        cells.append({"title": title, "source": code.strip()})
    return cells


def execute_cells(cells):
    namespace = {"__name__": "__notebook__"}
    old_cwd = Path.cwd()
    try:
        os.chdir(ROOT)
        for number, cell in enumerate(cells, 1):
            output = io.StringIO()
            with contextlib.redirect_stdout(output), warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive.*")
                exec(compile(cell["source"], f"supplement-cell-{number}", "exec"), namespace)
            cell["output"] = output.getvalue().rstrip()
            cell["number"] = number
        figure = namespace["fig"]
        (OUT / "figures").mkdir(parents=True, exist_ok=True)
        with plt.rc_context({"pdf.fonttype": 42}):
            figure.savefig(OUT / "figures/supplement_plot.pdf")
            figure.savefig(OUT / "figures/supplement_plot.png", dpi=300)
        plt.close(figure)
    finally:
        os.chdir(old_cwd)
    template = json.loads((ROOT / "analysis.ipynb").read_text())
    best = namespace["choose"](namespace["df"], 1.0)
    example = (f"At a $1 cap per benchmark run, {best['model']} "
               "is the highest-scoring option within budget.")
    notebook_cells = [{"cell_type": "markdown", "metadata": {}, "id": "title",
                       "source": ["# LLM Cost-Performance Analysis\n\n", INTRO]}]
    for cell in cells:
        notebook_cells.append({"cell_type": "code", "metadata": {},
                               "id": f"cell-{cell['number']}",
                               "source": cell["source"].splitlines(keepends=True),
                               "execution_count": cell["number"],
                               "outputs": ([{"output_type": "stream", "name": "stdout",
                                            "text": cell["output"] + "\n"}]
                                           if cell["output"] else [])})
        if cell["number"] == 4:
            notebook_cells.append({"cell_type": "markdown", "metadata": {},
                                   "id": "budget-example", "source": [example]})
    import base64
    notebook_cells[-1]["outputs"].append({
        "output_type": "display_data", "metadata": {},
        "data": {"image/png": base64.b64encode(
            (OUT / "figures/supplement_plot.png").read_bytes()).decode()}})
    template["cells"] = notebook_cells
    template["metadata"]["execution"] = {"method": "Sequential Python execution in a fresh namespace",
                                         "code_cells_executed": len(cells)}
    (ROOT / "programming_supplement.ipynb").write_text(json.dumps(template, indent=1)+"\n")
    (OUT / "run_output.txt").write_text(
        "\n".join(cell["output"] for cell in cells if cell["output"]) + "\n")
    return example


def paragraph(c, text, top, size=10.3, leading=13):
    style = ParagraphStyle("body", fontName="Helvetica", fontSize=size, leading=leading)
    p = Paragraph(text, style)
    _, height = p.wrap(541, 1000)
    p.drawOn(c, 36, top-height)
    return top-height


def heading(c, title, top):
    c.setFillColor(HexColor("#000000"))
    c.setFont("Helvetica-Bold", 11.5)
    c.drawString(36, top-11.5, title)
    return top-22


def syntax_colors(source):
    lines = source.splitlines()
    colors = [["#000000"]*len(line) for line in lines]
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        color = None
        if token.type == tokenize.COMMENT:
            color = "#606060"
        elif token.type == tokenize.STRING:
            color = "#006400"
        elif token.type == tokenize.NUMBER:
            color = "#633080"
        elif token.type == tokenize.NAME and keyword.iskeyword(token.string):
            color = "#0000A0"
        if color:
            for row in range(token.start[0]-1, token.end[0]):
                if row >= len(lines):
                    continue
                start = token.start[1] if row == token.start[0]-1 else 0
                end = token.end[1] if row == token.end[0]-1 else len(lines[row])
                colors[row][start:end] = [color]*(end-start)
    return lines, colors


def draw_code(c, cell, top):
    c.setFont("Helvetica", 8.5)
    c.setFillColor(HexColor("#555555"))
    c.drawString(36, top-CODE_SIZE, f"In [{cell['number']}]:")
    lines, styles = syntax_colors(cell["source"])
    for line, line_colors in zip(lines, styles):
        width = pdfmetrics.stringWidth(line, FONT, CODE_SIZE)
        if CODE_X + width > RIGHT:
            raise ValueError(f"Code line is too long at {CODE_SIZE}pt: {line}")
        text_object = c.beginText(CODE_X, top-CODE_SIZE)
        text_object.setFont(FONT, CODE_SIZE)
        offset = 0
        while offset < len(line):
            end = offset+1
            while end < len(line) and line_colors[end] == line_colors[offset]:
                end += 1
            text = line[offset:end]
            text_object.setFillColor(HexColor(line_colors[offset]))
            text_object.textOut(text)
            offset = end
        c.drawText(text_object)
        top -= CODE_LEADING
    top -= 5
    if cell["output"]:
        c.setFont("Helvetica", 8.5)
        c.setFillColor(HexColor("#555555"))
        c.drawString(36, top-CODE_SIZE, "Out:")
        c.setFont(FONT, CODE_SIZE)
        c.setFillColor(HexColor("#000000"))
        for line in cell["output"].splitlines():
            if CODE_X + pdfmetrics.stringWidth(line, FONT, CODE_SIZE) > RIGHT:
                raise ValueError(f"Output line is too long: {line}")
            c.drawString(CODE_X, top-CODE_SIZE, line)
            top -= CODE_LEADING
        top -= 7
    return top


def build():
    cells = read_cells()
    example = execute_cells(cells)
    font_path = ROOT / "assets/fonts/JetBrainsMono-Regular.ttf"
    pdfmetrics.registerFont(TTFont(FONT, str(font_path)))
    temp = ROOT / "tmp/pdfs"
    temp.mkdir(parents=True, exist_ok=True)
    base = temp / "notebook_base.pdf"
    c = canvas.Canvas(str(base), pagesize=(612, 792))
    c.setTitle("LLM Cost-Performance Analysis")
    c.setAuthor("Lingyun Zhu (AI-assisted project)")
    c.setFont("Helvetica-Bold", 16)
    c.drawString(36, 752, "LLM Cost-Performance Analysis")
    c.setFont("Helvetica", 10.5)
    c.drawString(36, 734, "Lingyun Zhu | Python Programming Supplement")
    repo = (ROOT / "repository_url.txt").read_text().strip()
    top = paragraph(c, f'<link href="{repo}">{repo}</link>', 723, 10, 12)-9
    top = paragraph(c, INTRO, top, 10.3, 13)-5
    top = heading(c, "Data preparation", top)
    top = draw_code(c, cells[0], top)
    top = draw_code(c, cells[1], top)
    top = heading(c, "Pareto frontier", top)
    top = draw_code(c, cells[2], top)
    if top < 27:
        raise ValueError(f"Page 1 overflow: {top}")
    c.showPage()
    top = heading(c, "Budget selection", 756)
    top = draw_code(c, cells[3], top)
    top = paragraph(c, example, top, 10.3, 13)
    top = heading(c, "Visualization", top)
    top = draw_code(c, cells[4], top)
    # Keep the vector figure at its original dimensions.
    chart_top = top
    figure_page = PdfReader(OUT / "figures/supplement_plot.pdf").pages[0]
    chart_bottom = chart_top - float(figure_page.mediabox.height)
    top = paragraph(c, "Teal points are efficient; dashed lines show budgets. Lines guide the eye; "
                    "some points overlap.", chart_bottom-3, 10, 12)-3
    top = paragraph(c, "Including the flagged row gives rho = 0.748 and 9 frontier points "
                    "(14 + 1 - 6 = 9): it dominates six prior frontier points. The 12-month window gives "
                    "n = 71, rho = 0.787, and 13 frontier points.",
                    top, 10.3, 13)-3
    top = paragraph(c, "Prices are historical estimates from different dates; run-cost normalization "
                    "was not independently reconstructed. Shared model families and score uncertainty "
                    "limit interpretation.", top, 10.3, 13)-3
    top = paragraph(c, '<b>Data:</b> <link href="https://huggingface.co/datasets/anonymous-noname/econ_eval">'
                    'econ_eval</link> (5e04088; downloaded Dec. 7, 2026), combining '
                    '<link href="https://epoch.ai/benchmarks">Epoch AI</link> and '
                    '<link href="https://artificialanalysis.ai/">Artificial Analysis</link> data. '
                    'Score spot-checks: Llama 4 Maverick 67.0%, Qwen3 235B 70.7%. '
                    'Publication status unverified; see source notes.',
                    top, 9.3, 11.5)-4
    top = paragraph(c, "AI assistance: code development, analysis checks, and layout.", top, 9.3, 11.5)
    if top < 27:
        raise ValueError(f"Page 2 overflow: {top}")
    c.save()
    reader = PdfReader(base)
    reader.pages[1].merge_transformed_page(figure_page, Transformation().translate(40, chart_bottom))
    writer = PdfWriter()
    writer.append_pages_from_reader(reader)
    writer.add_metadata({"/Title": "LLM Cost-Performance Analysis",
                         "/Author": "Lingyun Zhu (AI-assisted project)"})
    path = OUT / "pdf/UChicago_Programming_Supplement_Lingyun_Zhu_LLM.pdf"
    with path.open("wb") as stream:
        writer.write(stream)
    print(path.relative_to(ROOT))


if __name__ == "__main__":
    build()
