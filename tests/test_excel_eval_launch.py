"""Excel input, classifier evaluation, leaf summary with lift, tree comparison
and the one-click launcher's helpers."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jigyasa_app import data_prep, evaluation as ev
from jigyasa_app.tree_ops import TreeSession

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "sample_data"


def session_for(file, target, model, **params):
    df = pd.read_csv(SAMPLES / file)
    numeric = [c for c in df.columns if c != target and df[c].dtype != object]
    text = [c for c in df.columns if c != target and df[c].dtype == object]
    prepared = data_prep.prepare(df, target, model, numeric, text, val_fraction=0.3,
                                 drop_blank_rows=True)
    settings = {"max_depth": 3, "min_samples_leaf": 0.05, "random_state": 42}
    settings.update(params)
    return TreeSession(prepared, settings)


@pytest.fixture(scope="module")
def clf():
    return session_for("iris_classification.csv", "species", "classifier")


@pytest.fixture(scope="module")
def reg():
    return session_for("diabetes_regression.csv", "progression", "regressor")


# ---------- Excel ----------

def test_excel_reads_the_chosen_sheet_like_the_csv(tmp_path):
    iris = pd.read_csv(SAMPLES / "iris_classification.csv")
    path = tmp_path / "book.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"note": ["cover"]}).to_excel(writer, sheet_name="Cover", index=False)
        iris.to_excel(writer, sheet_name="Data", index=False)
    assert data_prep.excel_sheets(path) == ["Cover", "Data"]
    pd.testing.assert_frame_equal(data_prep.read_table(path, sheet="Data"), iris)


def test_excel_blank_rows_and_columns_are_dropped(tmp_path):
    iris = pd.read_csv(SAMPLES / "iris_classification.csv")
    path = tmp_path / "messy.xlsx"
    with pd.ExcelWriter(path) as writer:
        iris.to_excel(writer, index=False, startcol=2)
    pd.testing.assert_frame_equal(data_prep.read_table(path), iris)


def test_uploaded_excel_can_be_read_twice(tmp_path):
    path = tmp_path / "up.xlsx"
    pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}).to_excel(path, index=False)

    class Upload:
        name = "up.xlsx"

        def getvalue(self):
            return path.read_bytes()

    upload = Upload()
    assert data_prep.excel_sheets(upload) == ["Sheet1"]
    assert data_prep.read_table(upload, upload.name, "Sheet1").shape == (2, 2)
    assert data_prep.read_table(upload, upload.name, "Sheet1").shape == (2, 2)


def test_excel_errors_are_clear(tmp_path):
    bad = tmp_path / "bad.xlsx"
    bad.write_text("not a workbook")
    with pytest.raises(ValueError, match="Excel workbook"):
        data_prep.read_table(bad)
    with pytest.raises(ValueError, match=r"\.xls"):
        data_prep.read_table(tmp_path / "old.xls")
    header = tmp_path / "header.xlsx"
    pd.DataFrame(columns=["a", "b"]).to_excel(header, index=False)
    with pytest.raises(ValueError, match="no rows"):
        data_prep.read_table(header)


def test_whole_workflow_from_excel(tmp_path):
    df = pd.read_csv(SAMPLES / "diabetes_regression.csv")
    path = tmp_path / "diabetes.xlsx"
    df.to_excel(path, index=False)
    from_excel = data_prep.read_table(path)
    numeric = [c for c in df.columns if c != "progression" and df[c].dtype != object]
    text = [c for c in df.columns if c != "progression" and df[c].dtype == object]
    a = data_prep.prepare(from_excel, "progression", "regressor", numeric, text, 0.3, True)
    b = data_prep.prepare(df, "progression", "regressor", numeric, text, 0.3, True)
    pd.testing.assert_frame_equal(a.train_data, b.train_data, check_dtype=False)


# ---------- classifier evaluation ----------

def test_confusion_matrix_adds_up(clf):
    for part, y in (("train", clf.prepared.y_train), ("validation", clf.prepared.y_val)):
        matrix = ev.confusion(clf, part)
        assert matrix.values.sum() == len(y)
        accuracy = np.trace(matrix.values) / len(y)
        expected = clf.scores().train if part == "train" else clf.scores().validation
        assert accuracy == pytest.approx(expected)


def test_class_scores(clf):
    table = ev.class_scores(clf)
    assert list(table["Class"][:3]) == ["setosa", "versicolor", "virginica"]
    assert table["Rows"][:3].sum() == len(clf.prepared.y_val)
    assert table[["Precision", "Recall", "F1"]].le(1).all().all()
    assert table.iloc[3]["Recall"] == pytest.approx(ev.balanced_accuracy(clf))


# ---------- leaf summary ----------

def test_leaf_summary_classifier(clf):
    table = ev.leaf_summary(clf, "virginica")
    assert len(table) == clf.leaf_count()
    assert table["Rows (train)"].sum() == len(clf.prepared.train_data)
    assert table["Rows (validation)"].sum() == len(clf.prepared.val_data)
    lifts = table["virginica lift (train)"]
    assert (lifts.diff().dropna() <= 1e-12).all()  # highest lift first
    # Weighted average of the rates is the overall rate, so the average lift is 1
    share = table["Share of rows (train)"]
    assert (share * lifts).sum() == pytest.approx(1)
    assert table["Cumulative share of all virginica (train)"].iloc[-1] == pytest.approx(1)
    assert table["Cumulative share of rows (train)"].iloc[-1] == pytest.approx(1)


def test_leaf_summary_regressor(reg):
    table = ev.leaf_summary(reg)
    assert (table["Share of rows (train)"] * table["Lift (train)"]).sum() == pytest.approx(1)
    assert "Mean progression (validation)" in table.columns


def test_leaf_summary_download_has_every_class(clf):
    table = ev.leaf_summary(clf, all_classes=True)
    for c in ("setosa", "versicolor", "virginica"):
        assert f"{c} lift (validation)" in table.columns


def test_default_focus_is_least_common_class():
    session = session_for("iris_classification.csv", "species", "classifier")
    counts = session.prepared.y_train.value_counts()
    assert counts[ev.default_focus(session)] == counts.min()


# ---------- comparing trees ----------

def test_compare_trees_and_best(reg):
    pruned = reg.frozen_copy("Pruned")
    pruned.prune(0)
    table = ev.compare_trees({"Current tree": reg, "Pruned": pruned})
    assert list(table["Final groups"]) == [reg.leaf_count(), 1]
    assert list(table["Depth"]) == [3, 0]
    assert ev.best_tree(table) == "Current tree"


def test_ties_go_to_the_simpler_tree(clf):
    table = pd.DataFrame({"Tree": ["Big", "Small"], "Data": ["d", "d"],
                          "Predicts": ["y", "y"], "Training rows": [10, 10],
                          "Validation rows": [5, 5], "Final groups": [9, 3],
                          "Accuracy (validation)": [0.9, 0.9]})
    assert ev.best_tree(table) == "Small"


def test_no_best_tree_across_different_targets(clf, reg):
    table = ev.compare_trees({"A": clf, "B": reg})
    assert ev.best_tree(table) is None


# ---------- launcher ----------

def load_launcher():
    spec = importlib.util.spec_from_file_location("launch", ROOT / "launch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_launcher_files_exist():
    assert "launch.main()" in (ROOT / "Start jigyasa_tree.py").read_text()
    # E-mail services (Gmail) block these file types, even inside a zip
    blocked = {".bat", ".cmd", ".exe", ".js", ".ps1", ".vbs", ".msi", ".com", ".jar"}
    assert not [p for p in ROOT.rglob("*") if p.suffix.lower() in blocked
                and ".venv" not in p.parts]
    assert (ROOT / "Start jigyasa_tree.command").read_text().startswith("#!/bin/bash")


def test_launcher_reinstalls_when_requirements_change(tmp_path, monkeypatch):
    launch = load_launcher()
    monkeypatch.setattr(launch, "HERE", tmp_path)
    (tmp_path / "requirements.txt").write_text("streamlit\n")
    first = launch.install_state(None)
    (tmp_path / "requirements.txt").write_text("streamlit\nopenpyxl\n")
    assert launch.install_state(None) != first
    assert launch.find_library_file() is None
    (tmp_path / "jigyasa_tree-0.1.4-py3-none-any.whl").write_bytes(b"")
    assert launch.find_library_file().name == "jigyasa_tree-0.1.4-py3-none-any.whl"


def test_launcher_finds_a_free_port():
    launch = load_launcher()
    assert 8501 <= launch.free_port() < 8531


def test_launcher_says_why_it_sets_up(tmp_path, monkeypatch):
    launch = load_launcher()
    monkeypatch.setattr(launch, "HERE", tmp_path)
    monkeypatch.setattr(launch, "VENV", tmp_path / ".venv")
    monkeypatch.setattr(launch, "MARKER", tmp_path / ".venv" / "jigyasa_installed.txt")
    python = tmp_path / ".venv" / "python"
    monkeypatch.setattr(launch, "PYTHON", python)
    assert "First start" in launch.setup_reason("abc")
    python.parent.mkdir()
    python.write_text("")
    assert "did not finish" in launch.setup_reason("abc")
    (tmp_path / ".venv" / "jigyasa_installed.txt").write_text("old")
    assert "changed" in launch.setup_reason("abc")
    (tmp_path / ".venv" / "jigyasa_installed.txt").write_text("abc")
    assert launch.setup_reason("abc") is None


@pytest.mark.parametrize("folder,temporary", [
    ("C:/Users/pat/AppData/Local/Temp/Temp1_jigyasa_tree_app.zip/jigyasa_tree_app", True),
    ("C:/Users/pat/Downloads/jigyasa_tree_app.zip/jigyasa_tree_app", True),
    ("C:/Users/pat/Documents/jigyasa_tree_app", False),
])
def test_launcher_refuses_to_run_from_inside_the_zip(monkeypatch, folder, temporary):
    launch = load_launcher()
    monkeypatch.setattr(launch, "HERE", Path(folder))
    assert launch.started_from_temporary_folder() is temporary


def test_launcher_prefers_the_library_file_in_the_app_folder(tmp_path, monkeypatch):
    launch = load_launcher()
    app = tmp_path / "app"
    app.mkdir()
    (tmp_path / "jigyasa_tree-0.1.9-py3-none-any.whl").write_bytes(b"")
    (app / "jigyasa_tree-0.1.4-py3-none-any.whl").write_bytes(b"")
    monkeypatch.setattr(launch, "HERE", app)
    assert launch.find_library_file().parent == app


def test_launcher_reinstalls_when_the_library_build_changes(tmp_path, monkeypatch):
    launch = load_launcher()
    monkeypatch.setattr(launch, "HERE", tmp_path)
    (tmp_path / "requirements.txt").write_text("streamlit\n")
    wheel = tmp_path / "jigyasa_tree-0.1.4-py3-none-any.whl"
    wheel.write_bytes(b"first build")
    first = launch.install_state(wheel)
    wheel.write_bytes(b"second build, same name")
    assert launch.install_state(wheel) != first


# ---------- own training and validation files ----------

def test_own_split_is_used_and_text_values_come_from_training():
    df = pd.read_csv(SAMPLES / "diabetes_regression.csv")
    train, val = df.iloc[:300].copy(), df.iloc[300:].copy()
    val.loc[val.index[:3], "sex"] = "X"  # a value the training file never has
    combined, is_val = data_prep.combine_train_validation(train, val)
    numeric = [c for c in df.columns if c not in ("progression", "sex")]
    p = data_prep.prepare(combined, "progression", "regressor", numeric, ["sex"],
                          drop_blank_rows=True, validation_rows=is_val)
    assert len(p.train_data) == train.dropna().shape[0]
    assert len(p.val_data) == val.dropna().shape[0]
    assert p.spec.text_categories["sex"] == sorted(train["sex"].dropna().unique())


def test_validation_file_must_match_training_columns():
    df = pd.read_csv(SAMPLES / "iris_classification.csv")
    with pytest.raises(ValueError, match="missing columns"):
        data_prep.combine_train_validation(df, df.drop(columns=["petal width"]))
    bad = df.copy(); bad["petal width"] = "wide"
    with pytest.raises(ValueError, match="numbers in the training file"):
        data_prep.combine_train_validation(df, bad)
    combined, is_val = data_prep.combine_train_validation(df, df.assign(extra=1))
    assert list(combined.columns) == list(df.columns) and int(is_val.sum()) == len(df)


# ---------- scoring a file that has the target (test / holdout data) ----------

@pytest.mark.parametrize("file,target,model", [
    ("iris_classification.csv", "species", "classifier"),
    ("diabetes_regression.csv", "progression", "regressor"),
])
def test_holdout_file_keeps_target_and_gets_scores(file, target, model):
    from jigyasa_app import exports
    from jigyasa_app import naming as nm
    session = session_for(file, target, model)
    df = pd.read_csv(SAMPLES / file).head(40)
    out, _ = exports.score_new_data(session, df)
    pd.testing.assert_series_equal(out[target], df[target])  # target untouched
    result = ev.holdout_scores(session, out, nm.Naming(width=nm.node_width(session)))
    assert result["rows"] > 0
    assert ("Accuracy" in result) if model == "classifier" else ("R²" in result and "RMSE" in result)
    no_target, _ = exports.score_new_data(session, df.drop(columns=[target]))
    assert ev.holdout_scores(session, no_target, nm.Naming()) is None
