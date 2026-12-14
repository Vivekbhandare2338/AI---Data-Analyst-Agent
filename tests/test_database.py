from database import db


def test_history_roundtrip_and_clear(tmp_path):
    path = str(tmp_path / "app.db")
    db.init_db(path)
    db.log_analysis(path, "sales.csv", "upload", "manual")
    db.log_dataset_metadata(path, "sales.csv", 10, 3, ["a", "b", "c"])
    db.log_chat(path, "sales.csv", "total revenue?", "900", "statistical_analysis_tool")
    db.log_report(path, "sales.csv", "report.pdf", "PDF")
    assert len(db.fetch_history(path, "analysis_history")) == 1
    assert db.fetch_history(path, "chat_history")[0]["question"] == "total revenue?"
    db.clear_history(path)
    assert db.fetch_history(path, "reports") == []
