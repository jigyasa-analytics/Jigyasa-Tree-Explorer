"""Click-through tests of the Streamlit screens, using the bundled samples."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = 120


def start():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception
    return at


def by_label(widgets, text):
    for widget in widgets:
        if widget.label.startswith(text):
            return widget
    raise AssertionError(f"No widget labelled {text!r}: {[w.label for w in widgets]}")


def load_sample(at, sample):
    at.selectbox(key="sample_choice").select(sample).run()
    at.button(key="load_sample").click().run()
    assert not at.exception
    return at


ORIGINAL, PRUNE, RESULTS = ("3. View original tree", "4. Prune nodes and rebuild tree",
                             "5. Saved trees & results")


def train(at, prune_step=True):
    """Train with the default settings; then open the prune step (or stay on step 3)."""
    at.sidebar.radio(key="step").set_value("2. Set up and train").run()
    by_label(at.button, "Train the tree").click().run()
    assert not at.exception
    assert not at.error, [e.value for e in at.error]
    assert at.sidebar.radio(key="step").value == ORIGINAL
    if prune_step:
        at.sidebar.radio(key="step").set_value(PRUNE).run()
        assert not at.exception
    return at


def test_opens_on_load_step():
    at = start()
    assert at.header[0].value == "1. Load data"
    assert not at.error


def test_other_steps_ask_for_data_first():
    at = start()
    for step in ["2. Set up and train", ORIGINAL, PRUNE, RESULTS]:
        at.sidebar.radio(key="step").set_value(step).run()
        assert at.info, step


@pytest.mark.parametrize("sample,target,model", [
    ("Iris (classification)", "species", "classifier"),
    ("Diabetes (regression)", "progression", "regressor"),
])
def test_full_workflow(sample, target, model):
    at = load_sample(start(), sample)
    assert "Loaded" in at.success[0].value

    at.sidebar.radio(key="step").set_value("2. Set up and train").run()
    assert at.selectbox(key="target").value == target
    assert at.radio(key=f"model_type__{target}").value == model

    by_label(at.button, "Train the tree").click().run()
    assert not at.exception
    assert at.sidebar.radio(key="step").value == ORIGINAL
    assert "Tree trained" in at.success[0].value
    assert len(at.metric) == (3 if model == "classifier" else 4)  # + balanced accuracy
    assert len(at.get("component_instance")) == 1  # the zoomable tree
    assert any("Details for each Node" in h.value for h in at.subheader)
    assert any("Final groups" in h.value for h in at.subheader)

    at.sidebar.radio(key="step").set_value(PRUNE).run()
    assert not at.exception
    assert len(at.get("component_instance")) == 1  # the clickable tree
    assert not any("Details for each Node" in h.value for h in at.subheader)
    assert any(h.value == "Save and manage trees" for h in at.subheader)

    # Prune the first prunable node
    prune_box = by_label(at.selectbox, "Node to prune")
    node = prune_box.options[0]
    prune_box.select_index(0).run()
    by_label(at.button, "Prune this node").click().run()
    assert not at.exception
    assert "Pruned node" in at.success[0].value

    # Get suggestions for it and rebuild
    by_label(at.button, "Get suggestions").click().run()
    assert not at.exception
    assert any(df.key and df.key.startswith("sugg_table__") for df in at.dataframe)
    by_label(at.button, "Rebuild node with this split").click().run()
    assert not at.exception
    assert "Rebuilt node" in at.success[0].value

    # Undo, then reset
    by_label(at.button, "Undo:").click().run()
    assert "Undid" in at.info[0].value
    by_label(at.button, "Reset to original tree").click().run()
    assert not at.exception

    # Results page renders its downloads
    at.sidebar.radio(key="step").set_value(RESULTS).run()
    assert not at.exception
    assert len(at.get("download_button")) == 6


def test_training_error_is_shown_not_crashed():
    at = load_sample(start(), "Iris (classification)")
    at.sidebar.radio(key="step").set_value("2. Set up and train").run()
    by_label(at.checkbox, "Remove the").uncheck().run()
    by_label(at.button, "Train the tree").click().run()
    assert not at.exception
    assert any("blank" in e.value for e in at.error)
    assert at.sidebar.radio(key="step").value == "2. Set up and train"


def test_changing_target_updates_choices():
    at = load_sample(start(), "Iris (classification)")
    at.sidebar.radio(key="step").set_value("2. Set up and train").run()
    at.selectbox(key="target").select("petal length").run()
    assert not at.exception
    assert at.radio(key="model_type__petal length").value == "regressor"
    numeric = at.multiselect(key="numeric_cols__petal length")
    assert "petal length" not in numeric.value
    by_label(at.button, "Train the tree").click().run()
    assert not at.exception
    assert not at.error


def test_refuses_old_library_version(monkeypatch):
    import importlib.metadata
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.1.3")
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception
    assert any("0.1.4 or newer" in e.value for e in at.error)
    assert not at.header  # nothing else is shown


def test_extra_tree_settings_reach_the_library():
    at = load_sample(start(), "Iris (classification)")
    at.sidebar.radio(key="step").set_value("2. Set up and train").run()
    at.selectbox(key="splitter").select("random").run()
    at.number_input(key="max_leaf_nodes").set_value(3).run()
    at.number_input(key="random_state").set_value(7).run()
    at.slider(key="min_split_pct").set_value(10).run()
    by_label(at.button, "Train the tree").click().run()
    assert not at.exception
    session = at.session_state["session"]
    assert session.params["splitter"] == "random"
    assert session.params["max_leaf_nodes"] == 3
    assert session.params["random_state"] == 7
    assert session.params["min_samples_split"] == 0.10
    assert session.leaf_count() <= 3


def test_save_tree_then_use_it_in_results_and_check_it():
    at = train(load_sample(start(), "Diabetes (regression)"))
    prune_box = by_label(at.selectbox, "Node to prune")
    prune_box.select_index(0).run()
    by_label(at.button, "Prune this node").click().run()
    v = at.session_state["session"].version
    at.text_input(key=f"save_name__{v}").input("Pruned version").run()
    by_label(at.button, "Save this tree").click().run()
    assert not at.exception
    assert "Pruned version" in at.session_state["saved_trees"]

    # Edit the current tree further; the saved copy must not change
    saved_leaves = at.session_state["saved_trees"]["Pruned version"].leaf_count()
    by_label(at.button, "Reset to original tree").click().run()
    assert at.session_state["saved_trees"]["Pruned version"].leaf_count() == saved_leaves
    assert at.session_state["session"].leaf_count() != saved_leaves

    at.sidebar.radio(key="step").set_value(RESULTS).run()
    at.selectbox(key="keep__results_tree").select("Pruned version").run()
    assert not at.exception
    # The saved tree's results still match the library (checked in the background)
    from jigyasa_app import verify
    checks = verify.check_session(at.session_state["saved_trees"]["Pruned version"])
    assert all(c.passed for c in checks), verify.report_text(
        at.session_state["saved_trees"]["Pruned version"], checks)


def test_names_that_overwrite_data_columns_are_warned_about():
    at = train(load_sample(start(), "Iris (classification)"))
    at.sidebar.radio(key="step").set_value(RESULTS).run()
    # A prediction column called like the target would overwrite it
    at.text_input(key="keep__pred__Current tree").input("species").run()
    assert not at.exception
    assert any("species" in w.value and "overwrite" in w.value for w in at.warning)
    labelled = [b for b in at.get("download_button") if "training/validation" in b.proto.label][0]
    assert labelled.proto.disabled
    by_label(at.checkbox, "Overwrite these columns anyway").check().run()
    labelled = [b for b in at.get("download_button") if "training/validation" in b.proto.label][0]
    assert not labelled.proto.disabled


def test_bad_prefix_blocks_downloads():
    at = train(load_sample(start(), "Iris (classification)"))
    at.sidebar.radio(key="step").set_value(RESULTS).run()
    at.text_input(key="keep__prefix__Current tree").input("9x").run()
    assert any("not valid" in e.value for e in at.error)
    rules = [b for b in at.get("download_button") if "Python" in b.proto.label][0]
    assert rules.proto.disabled


def test_names_survive_moving_between_steps():
    at = train(load_sample(start(), "Iris (classification)"))
    at.sidebar.radio(key="step").set_value(RESULTS).run()
    at.text_input(key="keep__prefix__Current tree").input("CART").run()
    at.sidebar.radio(key="step").set_value(PRUNE).run()
    at.sidebar.radio(key="step").set_value(RESULTS).run()
    assert at.text_input(key="keep__prefix__Current tree").value == "CART"


def test_classifier_evaluation_and_leaf_summary_are_shown():
    at = train(load_sample(start(), "Iris (classification)"), prune_step=False)
    labels = [e.label for e in at.expander]
    assert any("Precision, Recall, F1 and Confusion Matrix" in label for label in labels)
    assert any(m.label == "Balanced accuracy" for m in at.metric)
    assert at.selectbox(key="keep__focus__species").value in ("setosa", "versicolor",
                                                              "virginica")
    at.selectbox(key="keep__focus__species").select("virginica").run()
    assert not at.exception
    assert any("virginica" in str(c) for df in at.dataframe for c in df.value.columns)


def test_regressor_has_leaf_summary_but_no_class_scores():
    at = train(load_sample(start(), "Diabetes (regression)"), prune_step=False)
    assert not any("Precision, Recall" in e.label for e in at.expander)
    assert any("Lift (train)" in df.value.columns for df in at.dataframe)


def test_comparison_table_lists_current_and_saved_trees():
    at = train(load_sample(start(), "Iris (classification)"))
    v = at.session_state["session"].version
    at.text_input(key=f"save_name__{v}").input("First").run()
    by_label(at.button, "Save this tree").click().run()
    by_label(at.selectbox, "Node to prune").select_index(0).run()
    by_label(at.button, "Prune this node").click().run()
    at.sidebar.radio(key="step").set_value(RESULTS).run()
    assert not at.exception
    tables = [df.value for df in at.dataframe if "Final groups" in df.value.columns]
    assert tables and list(tables[0]["Tree"]) == ["Current tree", "First"]


def test_split_quality_measures_are_explained():
    at = load_sample(start(), "Diabetes (regression)")
    at.sidebar.radio(key="step").set_value("2. Set up and train").run()
    box = at.selectbox(key="criterion__regressor")
    assert box.options == ["Squared error (variance) (squared_error)",
                           "Friedman's squared error (friedman_mse)",
                           "Absolute error (median) (absolute_error)",
                           "Poisson deviance (poisson)"]
    page = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
    for name in ("Squared error", "Friedman", "Absolute error", "Poisson"):
        assert name in page
    box.select("Absolute error (median) (absolute_error)").run()
    assert any(c.value.startswith("**Absolute error (median):**") for c in at.caption)
    by_label(at.button, "Train the tree").click().run()
    assert at.session_state["session"].params["criterion"] == "absolute_error"


def test_results_explain_labelled_vs_scored_and_have_no_library_check():
    at = train(load_sample(start(), "Iris (classification)"))
    at.sidebar.radio(key="step").set_value(RESULTS).run()
    assert any("Scored training/validation data or scored new data?" in i.value
               for i in at.info)
    assert not [b for b in at.button if "Run the check" in b.label]
    assert not [h for h in at.subheader if "jigyasa_tree library" in h.value]


def test_suggestion_settings_reach_the_library():
    at = train(load_sample(start(), "Iris (classification)"))
    session = at.session_state["session"]
    by_label(at.selectbox, "Node to prune").select_index(0).run()
    by_label(at.button, "Prune this node").click().run()
    crit_key = [k for k in at.session_state if str(k).startswith("keep__sugg_criterion__")]
    assert crit_key and at.session_state[crit_key[0]] == session.params["criterion"]
    at.selectbox(key=crit_key[0]).select("gini").run()
    leaf_key = crit_key[0].replace("sugg_criterion", "sugg_leaf")
    at.slider(key=leaf_key).set_value(20).run()
    by_label(at.button, "Get suggestions").click().run()
    assert not at.exception
    by_label(at.button, "Rebuild node with this split").click().run()
    assert at.session_state["session"].ops[-1][4] == {"criterion": "gini",
                                                      "min_samples_leaf": 0.2}


def test_original_tree_view_does_not_change_after_pruning():
    at = train(load_sample(start(), "Diabetes (regression)"))
    leaves_before = at.session_state["session"].leaf_count()
    by_label(at.selectbox, "Node to prune").select_index(0).run()
    by_label(at.button, "Prune this node").click().run()
    assert at.session_state["session"].leaf_count() < leaves_before
    at.sidebar.radio(key="step").set_value(ORIGINAL).run()
    assert not at.exception
    view = at.session_state["session"].original_view()
    assert view.leaf_count() == leaves_before
    nodes = [df.value for df in at.dataframe if "Path from the top" in df.value.columns][0]
    assert len(nodes) == len(view.node_table())
    leaves = [df.value for df in at.dataframe if "Lift (train)" in df.value.columns][0]
    assert len(leaves) == leaves_before


def test_own_training_and_validation_files():
    import pandas as pd
    df = pd.read_csv(Path(APP).parent / "sample_data" / "diabetes_regression.csv")
    train_df, val_df = df.iloc[:300].reset_index(drop=True), df.iloc[300:].reset_index(drop=True)
    at = start()
    at.radio(key="split_mode").set_value("two").run()
    at.session_state["raw_df"] = train_df
    at.session_state["raw_val_df"] = val_df
    at.session_state["file_name"] = "train.csv + val.csv"
    at.run()
    assert any("300 training rows" in s.value for s in at.success)
    at.sidebar.radio(key="step").set_value("2. Set up and train").run()
    assert not [s for s in at.slider if s.key == "val_pct"]
    assert any("validation file" in i.value for i in at.info)
    by_label(at.button, "Train the tree").click().run()
    assert not at.exception
    p = at.session_state["session"].prepared
    complete = lambda d: int(d.dropna().shape[0])
    assert len(p.train_data) == complete(train_df)
    assert len(p.val_data) == complete(val_df)


def test_node_dropdowns_show_only_row_counts():
    at = train(load_sample(start(), "Diabetes (regression)"))
    box = by_label(at.selectbox, "Node to prune")
    table = at.session_state["session"].node_table().set_index("Node")
    for option, node in zip(box.options, at.session_state["session"].prunable_nodes()):
        count = int(table.loc[node, "Rows (train)"])
        assert option == f"Node {node}: {count:,} training rows"
    assert not any("<=" in o or " is " in o for o in box.options)
