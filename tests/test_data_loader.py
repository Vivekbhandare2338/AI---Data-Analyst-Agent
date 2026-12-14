import io

import pandas as pd
import pytest

from modules import data_loader, data_cleaning


def test_csv_upload():
    data = b"name,score\nA,10\nB,20\n"
    df = data_loader.load_dataset_bytes(data, "x.csv")
    assert df.shape == (2, 2)
    assert list(df["score"]) == [10, 20]


def test_csv_latin1_encoding_fallback():
    data = "name,city\nJosé,São Paulo\n".encode("latin-1")
    df = data_loader.load_dataset_bytes(data, "x.csv")
    assert df.shape[0] == 1


def test_excel_upload_and_sheet_selection():
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        pd.DataFrame({"a": [1, 2]}).to_excel(w, sheet_name="First", index=False)
        pd.DataFrame({"b": [3, 4, 5]}).to_excel(w, sheet_name="Second", index=False)
    sheets = data_loader.get_excel_sheets(buf.getvalue(), "x.xlsx")
    assert sheets == ["First", "Second"]
    df = data_loader.load_dataset_bytes(buf.getvalue(), "x.xlsx", sheet_name="Second")
    assert list(df.columns) == ["b"] and len(df) == 3


def test_invalid_file_handling():
    with pytest.raises(ValueError):
        data_loader.load_dataset_bytes(b"{} ", "data.json")
    with pytest.raises(ValueError):
        data_loader.load_dataset_bytes(b"", "data.csv")


def test_duplicate_column_names_made_unique():
    df = data_loader.load_csv_bytes(b"a,a,a\n1,2,3\n")
    assert list(df.columns) == ["a", "a.1", "a.2"]


def test_missing_and_duplicate_detection_and_cleaning():
    df = pd.DataFrame({"x": [1.0, None, 1.0, 3.0], "y": ["a", "b", "a", "c"]})
    mr = data_cleaning.missing_report(df)
    assert mr.loc[mr["column"] == "x", "missing_count"].iloc[0] == 1
    assert data_cleaning.duplicate_report(df)["duplicate_rows"] == 1
    cleaned = data_cleaning.handle_missing(df, {"x": "median"})
    assert cleaned["x"].isna().sum() == 0
    assert len(data_cleaning.drop_duplicates(df)) == 3
    renamed = data_cleaning.rename_column(df, "y", "label")
    assert "label" in renamed.columns
    assert len(data_cleaning.filter_dataframe(df, "x", ">", 1)) == 1
