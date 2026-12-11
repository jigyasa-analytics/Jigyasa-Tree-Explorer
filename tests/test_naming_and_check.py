"""Column naming, overwrite checks, scoring with several trees, and the check
of the app's results against the jigyasa_tree library itself."""
import io
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from jigyasa_app import data_prep, exports, verify
from jigyasa_app import naming as nm
from jigyasa_app.tree_ops import TreeSession

SAMPLES = Path(__file__).resolve().parent.parent / "sample_data"
CASES = [("iris_classification.csv", "species", "classifier"),
         ("diabetes_regression.csv", "progression", "regressor")]


def session_for(file, target, model, **params):
    df = pd.read_csv(SAMPLES / file)
    numeric = [c for c in df.columns if c != target and df[c].dtype != object]
    text = [c for c in df.columns if c != target and df[c].dtype == object]
    prepared = data_prep.prepare(df, target, model, numeric, text, val_fraction=0.3,
                                 drop_blank_rows=True)
    settings = {"max_depth": 4, "min_samples_leaf": 0.05, "random_state": 42}
    settings.update(params)
    return df, TreeSession(prepared, settings)


def edited(session):
    """Prune, rebuild with a suggestion, and prune again."""
    node = [n for n in session.prunable_nodes() if n != 0][0]
    session.prune(node)
    table = session.suggest(node, session.prepared.spec.feature_names)
    session.rebuild(node, table["Feature Name"].iloc[0])
    session.prune(session.prunable_nodes()[0])
    return session


# ---------- naming ----------

def test_padded_and_prefixed_names():
    n = nm.Naming(prefix="N", pad=True, width=2)
    assert n.node(6) == "N06" and n.node(12) == "N12"
    assert nm.Naming(prefix="M").node(6) == "M6"
    assert n.rename_map(["NO6", "age", "NOx"]) == {"NO6": "N06"}
    assert n.rename_rule("df.loc[(df['a']<=1),'NO6']=1") == "df.loc[(df['a']<=1),'N06']=1"


def test_overwrite_is_detected_and_a_free_prefix_offered():
    existing = ["age", "N06", "income"]
    planned = nm.planned_columns(session_for(*CASES[1])[1],
                                 nm.Naming(prefix="N", pad=True, width=2), "scoring")
    assert nm.clashes(planned, existing) == ["N06"]
    assert nm.free_prefix(existing) == "M"
    assert nm.free_prefix(["N1", "M2"]) == "P"


def test_two_trees_with_the_same_names_are_caught():
    plans = {"A": ["NO0", "NO1", "leaf_node"], "B": ["NO0", "M1", "leaf_node"]}
    assert nm.shared_between(plans) == {"NO0": ["A", "B"], "leaf_node": ["A", "B"]}


def test_invalid_names():
    assert nm.naming_errors(nm.Naming(prefix="9x"), ["9x0"])
    assert nm.naming_errors(nm.Naming(), ["a", "a"])
    assert nm.naming_errors(nm.Naming(), ["a", " "])
    assert not nm.naming_errors(nm.Naming(prefix="CART_1"), ["CART_10", "leaf"])


def test_file_names_are_made_safe():
    assert nm.file_name("my rules", ".txt", "x") == "my rules.txt"
    assert nm.file_name("a/b:c", ".csv", "x") == "a_b_c.csv"
    assert nm.file_name("  ", ".py", "rules") == "rules.py"
    assert nm.file_name("model.PKL", ".pkl", "m") == "model.PKL"


# ---------- downloads with the chosen names ----------

def test_downloads_use_the_chosen_names():
    _, session = session_for(*CASES[0])
    n = nm.Naming(prefix="N", pad=True, width=2, leaf="grp", prediction="pred",
                  dataset="part")
    labelled = pd.read_csv(io.BytesIO(exports.labelled_data(session, n)))
    assert {"part", "grp", "pred", "N00", "N01"} <= set(labelled.columns)
    assert not [c for c in labelled.columns if nm.LIBRARY_NODE.match(c)]
    rules = exports.python_rules(session, n)
    assert "'N01'" in rules and "'NO1'" not in rules
    assert "column N01" in exports.readable_rules(session, n) or \
        "column N0" in exports.readable_rules(session, n)


def test_scoring_with_several_trees_never_mixes_columns():
    df, first = session_for(*CASES[1])
    _, second = session_for(*CASES[1], max_depth=2)
    new = df.drop(columns=["progression"]).head(30)
    new["N06"] = "keep me"  # the user's own column
    jobs = [(first, nm.Naming(prefix="M", pad=True, width=2)),
            (second, nm.default_naming(second, 3))]
    out, summaries = exports.score_with_trees(jobs, new)
    assert (out["N06"] == "keep me").all()
    assert {"M00", "M01", "P0", "P1", "scored", "P_scored", "leaf_node", "P_leaf_node"} \
        <= set(out.columns)
    assert len(summaries) == 2
    # Each tree's columns equal scoring that tree on its own
    alone, _ = exports.score_new_data(second, new.drop(columns=["N06"]),
                                      nm.default_naming(second, 3))
    for col in ["P0", "P1", "P_prediction", "P_leaf_node"]:
        pd.testing.assert_series_equal(out[col], alone[col])


# ---------- check against the library ----------

@pytest.mark.parametrize("file,target,model", CASES)
@pytest.mark.parametrize("names", [None, nm.Naming(prefix="CART", pad=True, width=2,
                                                   leaf="g", prediction="p", dataset="d",
                                                   scored="s")])
def test_app_results_match_the_library(file, target, model, names):
    df, session = session_for(file, target, model)
    edited(session)
    checks = verify.check_session(session, names, df.drop(columns=[target]).head(40))
    assert all(c.passed for c in checks), verify.report_text(session, checks)
    assert len(checks) == (13 if model == "classifier" else 12)


@pytest.mark.parametrize("params", [{"splitter": "random", "max_features": "sqrt"},
                                    {"ccp_alpha": 0.01, "max_leaf_nodes": 6},
                                    {"min_samples_split": 0.2, "min_impurity_decrease": 0.001}])
def test_matches_library_with_extra_settings(params):
    df, session = session_for(*CASES[0], **params)
    checks = verify.check_session(session, None, df.drop(columns=["species"]).head(20))
    assert all(c.passed for c in checks), verify.report_text(session, checks)


def test_check_finds_a_wrong_tree():
    _, session = session_for(*CASES[0])
    edited(session)
    session.ops = session.ops[:-1]  # forget the last edit: the rebuilt tree differs
    checks = verify.check_session(session)
    assert not all(c.passed for c in checks)


def test_saved_copy_is_independent():
    _, session = session_for(*CASES[0])
    copy_ = session.frozen_copy("Saved")
    edited(session)
    assert copy_.ops == [] and copy_.leaf_count() != session.leaf_count()
    assert all(c.passed for c in verify.check_session(copy_))
    assert all(c.passed for c in verify.check_session(session))


@pytest.mark.parametrize("file,target,model", CASES)
def test_check_kit_runs_on_its_own(tmp_path, file, target, model):
    df, session = session_for(file, target, model)
    edited(session)
    kit = verify.check_kit(session, nm.Naming(prefix="N", pad=True, width=2),
                           df.drop(columns=[target]).head(25))
    zipfile.ZipFile(io.BytesIO(kit)).extractall(tmp_path)
    result = subprocess.run([sys.executable, "check_with_library.py"], cwd=tmp_path,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "FAIL" not in result.stdout and "9 of 9 checks passed" in result.stdout


# ---------- suggestion settings (library 0.1.4: split parameters) ----------

@pytest.mark.parametrize("file,target,model,criterion", [
    ("iris_classification.csv", "species", "classifier", "gini"),
    ("diabetes_regression.csv", "progression", "regressor", "absolute_error"),
])
def test_suggestion_settings_are_used_and_match_the_library(file, target, model, criterion):
    df, session = session_for(file, target, model)
    node = [n for n in session.prunable_nodes() if n != 0][0]
    session.prune(node)
    rows = int(session.tree.node_train[f"NO{node}"].sum())
    table = session.suggest(node, session.prepared.spec.feature_names, criterion, 0.3)
    left = "Left Node Samples" if "Left Node Samples" in table else "left Node Samples"
    smallest = min(table[left].astype(int).min(), table["Right Node Samples"].astype(int).min())
    assert smallest >= 0.3 * rows - 1
    session.rebuild(node, table["Feature Name"].iloc[0])
    assert session.ops[-1][4] == {"criterion": criterion, "min_samples_leaf": 0.3}
    checks = verify.check_session(session, None, df.drop(columns=[target]).head(30))
    assert all(c.passed for c in checks), verify.report_text(session, checks)


def test_default_suggestion_settings_add_nothing():
    _, session = session_for(*CASES[0])
    node = [n for n in session.prunable_nodes() if n != 0][0]
    session.prune(node)
    criterion = session.params.get("criterion")
    table = session.suggest(node, session.prepared.spec.feature_names, criterion, 0.05)
    session.rebuild(node, table["Feature Name"].iloc[0])
    assert session.ops[-1][4] == {}


def test_check_kit_replays_suggestion_settings(tmp_path):
    df, session = session_for(*CASES[0])
    node = [n for n in session.prunable_nodes() if n != 0][0]
    session.prune(node)
    table = session.suggest(node, session.prepared.spec.feature_names, "gini", 0.2)
    session.rebuild(node, table["Feature Name"].iloc[0])
    zipfile.ZipFile(io.BytesIO(verify.check_kit(session))).extractall(tmp_path)
    result = subprocess.run([sys.executable, "check_with_library.py"], cwd=tmp_path,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "FAIL" not in result.stdout
