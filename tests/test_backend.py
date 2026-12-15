"""Tests for data preparation, tree operations and exports. Run with: pytest"""
import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from jigyasa_app import data_prep as dp
from jigyasa_app import exports as ex
from jigyasa_app.tree_ops import TreeSession

SAMPLES = Path(__file__).resolve().parent.parent / "sample_data"


def load(name):
    return dp.read_csv(SAMPLES / name)


def session_for(name, target, **params):
    df = load(name)
    report = dp.analyse_columns(df, target)
    model_type = dp.suggest_model_type(df[target])
    prepared = dp.prepare(df, target, model_type, report.numeric, report.text)
    crit = "entropy" if model_type == "classifier" else "squared_error"
    settings = {"max_depth": 3, "min_samples_leaf": 0.05, "criterion": crit, "random_state": 42}
    settings.update(params)
    return TreeSession(prepared, settings)


@pytest.fixture
def clf():
    return session_for("iris_classification.csv", "species")


@pytest.fixture
def reg():
    return session_for("diabetes_regression.csv", "progression")


# ---------- data preparation ----------

def test_read_csv_errors(tmp_path):
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    with pytest.raises(ValueError, match="empty"):
        dp.read_csv(empty)
    header_only = tmp_path / "header.csv"
    header_only.write_text("a,b\n")
    with pytest.raises(ValueError, match="no rows"):
        dp.read_csv(header_only)


def test_analyse_columns_sorts_columns():
    df = pd.DataFrame({
        "num": [1.0, 2.0, np.nan, 4.0],
        "flag": [True, False, True, False],
        "town": ["A", "B", "A", "C"],
        "id": ["x1", "x2", "x3", "x4"],
        "blank": [np.nan] * 4,
        "y": [0, 1, 0, 1],
    })
    df = pd.concat([df] * 6, ignore_index=True)
    df["id"] = [f"id{i}" for i in range(len(df))]
    report = dp.analyse_columns(df, "y")
    assert report.numeric == ["num", "flag"]
    assert report.text == ["town"]
    assert set(report.unusable) == {"id", "blank"}
    assert report.blanks["num"] == 6


def test_suggest_model_type():
    assert dp.suggest_model_type(pd.Series(["a", "b"])) == "classifier"
    assert dp.suggest_model_type(pd.Series([0, 1, 1, 0])) == "classifier"
    assert dp.suggest_model_type(pd.Series(np.linspace(0, 1, 50))) == "regressor"
    assert dp.suggest_model_type(pd.Series(range(100))) == "regressor"


def test_prepare_converts_text_and_drops_blank_rows():
    df = load("iris_classification.csv")
    report = dp.analyse_columns(df, "species")
    p = dp.prepare(df, "species", "classifier", report.numeric, report.text, val_fraction=0.2)
    assert p.rows_removed == 3
    assert p.rows_used == len(df) - 3
    assert "region = North" in p.spec.feature_names
    assert set(p.train_data.columns) == set(p.spec.feature_names) | {"species"}
    assert len(p.train_data) + len(p.val_data) == p.rows_used


def test_prepare_refuses_blank_rows_when_asked():
    df = load("iris_classification.csv")
    report = dp.analyse_columns(df, "species")
    with pytest.raises(ValueError, match="blank"):
        dp.prepare(df, "species", "classifier", report.numeric, report.text,
                   drop_blank_rows=False)


def test_prepare_rejects_text_target_for_regression():
    df = load("iris_classification.csv")
    with pytest.raises(ValueError, match="must contain numbers"):
        dp.prepare(df, "species", "regressor", ["sepal length"], [])


def test_prepare_rejects_reserved_names():
    df = pd.DataFrame({"NO1": range(30), "y": [0, 1] * 15})
    with pytest.raises(ValueError, match="reserved"):
        dp.prepare(df, "y", "classifier", ["NO1"], [])


def test_prepare_needs_enough_rows():
    df = pd.DataFrame({"a": range(5), "y": [0, 1, 0, 1, 0]})
    with pytest.raises(ValueError, match="at least"):
        dp.prepare(df, "y", "classifier", ["a"], [])


def test_features_for_new_data_marks_incomplete_and_unseen():
    df = load("diabetes_regression.csv")
    report = dp.analyse_columns(df, "progression")
    p = dp.prepare(df, "progression", "regressor", report.numeric, report.text)
    new = df.drop(columns="progression").dropna().head(5).copy()
    new.loc[new.index[0], "bmi"] = np.nan
    new.loc[new.index[1], "sex"] = "Unknown"
    result = dp.features_for_new_data(new, p.spec)
    assert list(result.features.columns) == p.spec.feature_names
    assert result.complete.tolist() == [False, True, True, True, True]
    assert result.unseen == {"sex": 1}
    with pytest.raises(ValueError, match="missing columns"):
        dp.features_for_new_data(new.drop(columns="bmi"), p.spec)


# ---------- tree operations ----------

def assert_consistent(session):
    """Every training row sits in exactly one leaf, matching scikit-learn."""
    table = session.node_table()
    leaves = table.loc[table["Type"] != "Split", "Node"].tolist()
    flags = session.tree.node_train[[f"NO{n}" for n in leaves]]
    assert (flags.sum(axis=1) == 1).all()
    flagged = flags.idxmax(axis=1).str[2:].astype(int).to_numpy()
    assert (session.leaf_of(session.prepared.X_train) == flagged).all()


@pytest.mark.parametrize("which", ["clf", "reg"])
def test_prune_suggest_rebuild_cycle(request, which):
    s = request.getfixturevalue(which)
    node = s.prunable_nodes()[0]
    s.prune(node)
    assert node in s.rebuildable_nodes()
    table = s.suggest(node, s.prepared.spec.feature_names)
    s.rebuild(node, table["Feature Name"].iloc[0])
    assert node in s.prunable_nodes()
    assert_consistent(s)
    assert s.version == 2


def test_undo_and_reset_restore_the_tree(reg):
    original = reg.node_table()
    node = reg.prunable_nodes()[1]
    reg.prune(node)
    reg.suggest(node, reg.prepared.spec.feature_names)
    reg.rebuild(node, reg.prepared.spec.feature_names[0])
    reg.undo()
    reg.undo()
    pd.testing.assert_frame_equal(reg.node_table(), original)
    reg.prune(node)
    reg.reset()
    pd.testing.assert_frame_equal(reg.node_table(), original)
    reg.undo()
    assert node in reg.rebuildable_nodes()
    assert_consistent(reg)


def test_undo_with_nothing_to_undo(clf):
    with pytest.raises(ValueError, match="nothing to undo"):
        clf.undo()


def test_library_errors_reach_the_app(clf):
    node = clf.prunable_nodes()[0]
    with pytest.raises(ValueError, match="has not been pruned"):
        clf.suggest(node, clf.prepared.spec.feature_names)
    clf.prune(node)
    with pytest.raises(ValueError, match="at least one variable"):
        clf.suggest(node, [])


def test_scores_and_original_scores(clf, reg):
    assert 0 <= clf.scores().validation <= 1
    assert clf.scores() == clf.original_scores
    r = reg.scores()
    assert r.name == "R²" and r.extra_name == "RMSE" and r.extra_validation > 0


def test_node_table_words_text_splits(reg):
    paths = " ".join(reg.node_table()["Path from the top"])
    assert "sex = F <=" not in paths


def test_plot_png(clf):
    png = clf.plot_png()
    assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_no_console_output(capsys, reg):
    node = reg.prunable_nodes()[0]
    reg.prune(node)
    reg.suggest(node, reg.prepared.spec.feature_names)
    assert capsys.readouterr().out == ""


# ---------- exports ----------

def test_readable_and_python_rules(clf):
    text = ex.readable_rules(clf)
    assert "IF" in text and "THEN species" in text
    code = ex.python_rules(clf)
    df = clf.prepared.train_data.copy()
    for line in code.splitlines():
        if line and not line.startswith("#"):
            exec(line, {}, {"df": df})
    node_train, _ = clf.tree.get_node_data()
    for col in [c for c in node_train.columns if c.startswith("NO")]:
        assert (df[col].fillna(0) == node_train[col]).all()


def test_labelled_data(reg):
    out = pd.read_csv(io.BytesIO(ex.labelled_data(reg)))
    assert set(out["dataset"]) == {"train", "validation"}
    assert len(out) == reg.prepared.rows_used
    assert {"leaf_node", "prediction", "NO0"} <= set(out.columns)


def test_score_new_data(reg):
    new = load("diabetes_new_rows.csv")
    scored, summary = ex.score_new_data(reg, new)
    assert summary == {"tree": "Current tree", "rows": 25, "scored": 24, "not_scored": 1,
                       "unseen_categories": {"sex": 1}}
    assert len(scored) == 25
    assert scored["prediction"].isna().sum() == 1
    complete = scored[scored["scored"]]
    assert complete["leaf_node"].notna().all()


def test_model_file_loads_back(clf, tmp_path):
    from jigyasa_tree import JigyasaTreeClassifier
    path = tmp_path / "m.pkl"
    path.write_bytes(ex.model_file(clf))
    loaded = JigyasaTreeClassifier.load(path)
    X = clf.prepared.X_val
    assert (loaded.model.predict(X) == clf.predict(X)).all()


def test_model_file_has_no_figure(reg, tmp_path):
    from jigyasa_tree import JigyasaTreeRegressor
    reg.tree.plot()
    path = tmp_path / "m.pkl"
    path.write_bytes(ex.model_file(reg))
    assert JigyasaTreeRegressor.load(path).plot_result is None
    reg.plot_png()
    assert reg.tree.plot_result is None


def test_plot_survives_pyplot_being_cleared(clf):
    import matplotlib.pyplot as plt
    plt.figure()
    plt.close("all")
    assert clf.plot_png()[:4] == b"\x89PNG"


@pytest.mark.parametrize("which", ["clf", "reg"])
def test_picture_has_a_box_for_every_node(request, which):
    from PIL import Image
    s = request.getfixturevalue(which)
    s.prune(s.prunable_nodes()[0])
    pic = s.picture()
    image = Image.open(io.BytesIO(pic.png))
    assert (image.width, image.height) == (pic.width, pic.height)
    reachable = {int(n) for n, _, _ in s._walk()}
    assert set(pic.boxes) == reachable
    for x0, y0, x1, y1 in pic.boxes.values():
        assert 0 <= x0 < x1 <= pic.width and 0 <= y0 < y1 <= pic.height
    # Boxes must not overlap, so a click always means one node.
    boxes = list(pic.boxes.values())
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def test_node_kind(clf):
    node = clf.prunable_nodes()[0]
    assert clf.node_kind(node) == "split"
    clf.prune(node)
    assert clf.node_kind(node) == "pruned"
    leaves = [n for n in clf.node_table()["Node"] if clf.node_kind(n) == "leaf"]
    assert leaves
