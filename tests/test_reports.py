import io

import openpyxl
import pandas as pd

from modules import eda_engine, report_generator
from modules.dashboard_generator import detect_kpis


def test_pdf_report_bytes():
    df = pd.DataFrame({"cat": ["A", "B"], "revenue": [10.0, 20.0]})
    pdf = report_generator.generate_pdf_report(
        "demo.csv", df, kpis=detect_kpis(df), eda=eda_engine.eda_summary(df),
        insights="Revenue is concentrated in category B.")
    assert pdf[:4] == b"%PDF"
    assert len(pdf) > 1000


def test_excel_report_sheets():
    sheets = report_generator.build_standard_sheets(
        original=pd.DataFrame({"a": [1]}), cleaned=pd.DataFrame({"a": [1]}),
        stats=pd.DataFrame({"column": ["a"], "mean": [1.0]}),
        missing=pd.DataFrame({"column": ["a"], "missing_count": [0]}),
        kpis=[{"label": "Rows", "value": 1}])
    data = report_generator.generate_excel_report(sheets)
    wb = openpyxl.load_workbook(io.BytesIO(data))
    assert "Original Data" in wb.sheetnames
    assert "KPI Summary" in wb.sheetnames


def test_excel_sheet_name_sanitised():
    data = report_generator.generate_excel_report({"bad/name:with*chars": pd.DataFrame({"a": [1]})})
    wb = openpyxl.load_workbook(io.BytesIO(data))
    assert len(wb.sheetnames) == 1 and "/" not in wb.sheetnames[0]
