"""v10: each distinct tree is drawn once, each step opens at its top, and the
message after pruning says whether any prediction changed."""
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from jigyasa_app import data_prep
from jigyasa_app.tree_ops import TreeSession

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")


def iris_session(depth=4):
    df = pd.read_csv(ROOT / "sample_data" / "iris_classification.csv")
    report = data_prep.analyse_columns(df, "species")
    prepared = data_prep.prepare(df, "species", "classifier", report.numeric, report.text,
                                 val_fraction=0.3)
    return TreeSession(prepared, {"max_depth": depth, "min_samples_leaf": 0.02,
                                  "random_state": 42})


def same_class_node(session):
    for node in session.prunable_nodes():
        if node != 0 and len(session.classes_below(node)) == 1:
            return node
    raise AssertionError("no split whose final groups all predict one class")


def changing_node(session):
    for node in session.prunable_nodes():
        if len(session.classes_below(node)) > 1:
            return node
    raise AssertionError("no split whose final groups predict different classes")


def test_fingerprint_matches_identical_trees_only():
    session = iris_session()
    assert session.fingerprint() == session.original_view().fingerprint()
    before = session.fingerprint()
    session.prune(changing_node(session))
    assert session.fingerprint() != before
    session.undo()
    assert session.fingerprint() == before


def test_classes_below_agrees_with_pruning():
    """Pruning a node whose final groups all predict one class changes no
    prediction and no score; pruning another node does change predictions."""
    session = iris_session()
    p = session.prepared
    node = same_class_node(session)
    before = session.predict(p.X_train), session.predict(p.X_val), session.scores()
    session.prune(node)
    assert (session.predict(p.X_train) == before[0]).all()
    assert (session.predict(p.X_val) == before[1]).all()
    assert session.scores().validation == before[2].validation
    session.undo()
    session.prune(changing_node(session))
    changed = (session.predict(p.X_train) != before[0]).sum()
    assert changed > 0


def start_on_prune_step(depth=4):
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    session = iris_session(depth)
    at.session_state["raw_df"] = pd.read_csv(ROOT / "sample_data" / "iris_classification.csv")
    at.session_state["raw_val_df"] = None
    at.session_state["file_name"] = "iris_classification.csv"
    at.session_state["session"] = session
    at.sidebar.radio(key="step").set_value("4. Prune nodes and rebuild tree").run()
    assert not at.exception
    return at, session


def test_each_distinct_tree_is_drawn_once(monkeypatch):
    calls = []
    real = TreeSession.picture

    def counting(self):
        calls.append(self.fingerprint())
        return real(self)

    monkeypatch.setattr(TreeSession, "picture", counting)
    at, session = start_on_prune_step()
    for step in ["3. View original tree", "5. Saved trees & results",
                 "4. Prune nodes and rebuild tree", "3. View original tree"]:
        at.sidebar.radio(key="step").set_value(step).run()
        assert not at.exception
    assert len(calls) == 1  # original, current and step 5 are the same tree

    at.sidebar.radio(key="step").set_value("4. Prune nodes and rebuild tree").run()
    node = changing_node(session)
    at.selectbox(key=f"prune_node__{session.version}").select(node).run()
    next(b for b in at.button if b.label == "Prune this node").click().run()
    assert len(calls) == 2  # the pruned tree is new
    next(b for b in at.button if b.label.startswith("Undo")).click().run()
    assert len(calls) == 2  # undo brings back a tree already drawn


def test_prune_message_says_when_nothing_changed():
    at, session = start_on_prune_step()
    node = same_class_node(session)
    at.selectbox(key=f"prune_node__{session.version}").select(node).run()
    next(b for b in at.button if b.label == "Prune this node").click().run()
    message = at.success[0].value
    assert f"Pruned node {node}. No prediction changed" in message


def test_prune_message_counts_changed_rows():
    at, session = start_on_prune_step()
    node = changing_node(session)
    at.selectbox(key=f"prune_node__{session.version}").select(node).run()
    next(b for b in at.button if b.label == "Prune this node").click().run()
    message = at.success[0].value
    assert "The prediction changed for" in message and "validation rows" in message


def test_step_change_scrolls_to_top_once():
    at, _ = start_on_prune_step()
    first = at.session_state["step_changes"]
    at.run()  # same step: no new scroll
    assert at.session_state["step_changes"] == first
    at.sidebar.radio(key="step").set_value("5. Saved trees & results").run()
    assert at.session_state["step_changes"] == first + 1
    assert at.session_state["shown_step"] == "5. Saved trees & results"


def test_app_is_named_jigyasa_tree_explorer():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert at.title[0].value == "🌳 Jigyasa Tree Explorer"
    assert np.all([not e for e in at.exception])
