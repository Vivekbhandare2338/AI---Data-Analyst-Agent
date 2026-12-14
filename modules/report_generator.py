"""Report generation: PDF (ReportLab) and Excel (openpyxl via pandas).

Reports contain only numbers computed from the actual dataset. PDF chart
images are embedded only when kaleido is available; otherwise the report
states this honestly (charts remain downloadable from the app as HTML).
"""
from __future__ import annotations

import io

import pandas as pd


def _safe_sheet(name: str, used: set) -> str:
    base = "".join(c if c not in r"\/?*[]:" else " " for c in str(name)).strip()[:31] or "Sheet"
    name, i = base, 1
    while name in used:
        suffix = f"_{i}"
        name = base[:31 - len(suffix)] + suffix
        i += 1
    used.add(name)
    return name


def generate_excel_report(sheets: dict) -> bytes:
    """sheets: {sheet_name: DataFrame}. Only non-empty sheets are written."""
    buf = io.BytesIO()
    used: set = set()
    written = 0
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            if frame is None:
                continue
            if isinstance(frame, pd.DataFrame) and frame.empty and len(frame.columns) == 0:
                continue
            pd.DataFrame(frame).to_excel(writer, sheet_name=_safe_sheet(name, used), index=False)
            written += 1
    if written == 0:
        raise ValueError("No data available to include in the Excel report.")
    return buf.getvalue()


def _kpi_table_data(kpis: list) -> list:
    rows = [["Metric", "Value", "Source column / note"]]
    for k in kpis or []:
        rows.append([str(k.get("label", "")), str(k.get("value", "")), str(k.get("note", ""))])
    return rows


def generate_pdf_report(dataset_name: str, df: pd.DataFrame, kpis: list = None,
                        eda: dict = None, insights: str = "", ml_summary: str = "",
                        figures: list = None) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (Image, Paragraph, SimpleDocTemplate,
                                    Spacer, Table, TableStyle)

    buf = io.BytesIO()
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.8*cm, rightMargin=1.8*cm,
                            topMargin=1.8*cm, bottomMargin=1.8*cm,
                            title=f"AI Data Analyst Report — {dataset_name}")
    story = []
    story.append(Paragraph("AI-Powered Data Analyst Agent", styles["Title"]))
    story.append(Paragraph(f"Analytical report for dataset: <b>{dataset_name}</b>", styles["Heading2"]))
    story.append(Paragraph(f"Rows: {df.shape[0]} &nbsp;|&nbsp; Columns: {df.shape[1]} &nbsp;|&nbsp; "
                           f"Columns: {', '.join(str(c) for c in df.columns)}", styles["BodyText"]))
    story.append(Spacer(1, 10))

    def _table(data, widths=None):
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3864")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2f8")]),
        ]))
        return t

    story.append(Paragraph("Key performance indicators", styles["Heading2"]))
    if kpis:
        story.append(_table(_kpi_table_data(kpis), widths=[6*cm, 4*cm, 7*cm]))
    else:
        story.append(Paragraph("No KPIs could be computed from this dataset's schema.", styles["BodyText"]))
    story.append(Spacer(1, 10))

    if eda:
        story.append(Paragraph("Data quality summary", styles["Heading2"]))
        q = eda.get("quality", {}) if isinstance(eda, dict) else {}
        dup = q.get("duplicates", {}) if isinstance(q, dict) else {}
        mr = q.get("missing") if isinstance(q, dict) else None
        lines = [f"Duplicate rows: {dup.get('duplicate_rows', 'n/a')}",
                 f"Constant columns: {q.get('constant_columns', [])}",
                 f"Total missing cells: {q.get('total_missing_cells', 'n/a')}"]
        if mr is not None and len(mr):
            rows = [["Column", "Missing", "Missing %"]] + [[str(r.column), str(r.missing_count), str(r.missing_pct)] for r in mr.itertuples()]
            story.append(_table(rows, widths=[8*cm, 4*cm, 4*cm]))
            story.append(Spacer(1, 6))
        for ln in lines:
            story.append(Paragraph(f"• {ln}", styles["BodyText"]))
        stats = eda.get("stats") if isinstance(eda, dict) else None
        if stats is not None and len(stats):
            story.append(Spacer(1, 8))
            story.append(Paragraph("Descriptive statistics (numeric columns)", styles["Heading2"]))
            show = stats.head(30)
            cols = [c for c in ["column", "mean", "median", "std", "min", "max"] if c in show.columns]
            rows = [[str(c) for c in cols]] + [[f"{v:.4g}" if isinstance(v, float) else str(v) for v in row] for row in show[cols].itertuples(index=False)]
            story.append(_table(rows))
        tops = eda.get("top_correlations") if isinstance(eda, dict) else None
        if tops:
            story.append(Spacer(1, 8))
            story.append(Paragraph("Strongest correlations", styles["Heading2"]))
            rows = [["Column A", "Column B", "r"]] + [[t["a"], t["b"], str(t["correlation"])] for t in tops]
            story.append(_table(rows, widths=[6*cm, 6*cm, 3*cm]))
    story.append(Spacer(1, 10))

    embedded = 0
    if figures:
        story.append(Paragraph("Selected visualizations", styles["Heading2"]))
        for title, fig in figures:
            try:
                img_bytes = fig.to_image(format="png", width=900, height=450)
                story.append(Paragraph(str(title), styles["Heading3"]))
                story.append(Image(io.BytesIO(img_bytes), width=16*cm, height=8*cm))
                embedded += 1
            except Exception:
                continue
        if embedded == 0:
            story.append(Paragraph("Chart images could not be rendered into this PDF (kaleido not "
                                   "available in this environment). Charts remain available in the "
                                   "application and as downloadable HTML.", styles["BodyText"]))
    if insights:
        story.append(Spacer(1, 8))
        story.append(Paragraph("AI-generated insights (from verified calculations)", styles["Heading2"]))
        for para in str(insights).split("\n"):
            if para.strip():
                story.append(Paragraph(para.strip().replace("&", "&amp;"), styles["BodyText"]))
    if ml_summary:
        story.append(Spacer(1, 8))
        story.append(Paragraph("Machine learning results", styles["Heading2"]))
        story.append(Paragraph(str(ml_summary).replace("&", "&amp;"), styles["BodyText"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph("Limitations", styles["Heading2"]))
    story.append(Paragraph("All figures in this report were computed from the uploaded dataset. "
                           "Anomalies are statistical outliers for review, not confirmed errors or fraud. "
                           "Forecasts are model estimates, not guarantees of future results. "
                           "Correlation does not imply causation.", styles["BodyText"]))
    doc.build(story)
    return buf.getvalue()


def build_standard_sheets(original=None, cleaned=None, stats=None, missing=None,
                          anomalies=None, predictions=None, kpis=None) -> dict:
    sheets = {}
    if original is not None:
        sheets["Original Data"] = original
    if cleaned is not None:
        sheets["Cleaned Data"] = cleaned
    if stats is not None and len(stats):
        sheets["Statistical Summary"] = stats
    if missing is not None and len(missing):
        sheets["Missing Value Report"] = missing
    if anomalies is not None and len(anomalies):
        sheets["Anomaly Records"] = anomalies
    if predictions is not None and len(predictions):
        sheets["Prediction Results"] = predictions
    if kpis:
        sheets["KPI Summary"] = pd.DataFrame(kpis)
    return sheets
