"""Jigyasa Tree Explorer: build, view, prune and refine decision trees without code.

Run with:  streamlit run app.py
"""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from collections import OrderedDict
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from packaging.version import Version

from jigyasa_app import data_prep, evaluation, exports
from jigyasa_app import naming as nm
from jigyasa_app.tree_ops import TreeSession
from jigyasa_app.viewer import tree_viewer

MIN_LIBRARY = "0.1.4"
SAMPLES = Path(__file__).parent / "sample_data"
LOGO = Path(__file__).parent / "assets" / "jigyasa_analytics_logo.jpg"
SAMPLE_FILES = {
    "Iris (classification)": "iris_classification.csv",
    "Diabetes (regression)": "diabetes_regression.csv",
}
STEPS = ["1. Load data", "2. Set up and train", "3. View original tree",
         "4. Prune nodes and rebuild tree", "5. Saved trees & results"]

#st.set_page_config(page_title="Jigyasa Tree Explorer", page_icon="🌳", layout="wide")
st.set_page_config(page_title="Jigyasa Tree Explorer",
                   page_icon=str(LOGO) if LOGO.exists() else "🌳",
                   layout="wide")

# ---------- helpers ----------

def library_ok() -> bool:
    try:
        installed = version("jigyasa_tree")
    except PackageNotFoundError:
        st.error("The jigyasa_tree library is not installed. See the README for how to install it.")
        return False
    if Version(installed) < Version(MIN_LIBRARY):
        st.error(
            f"This app needs jigyasa_tree {MIN_LIBRARY} or newer (the version with the review "
            f"fixes). Version {installed} is installed. See the README for how to update it."
        )
        return False
    return True


def flash(kind: str, message: str) -> None:
    st.session_state.setdefault("flash", []).append((kind, message))


def show_flash() -> None:
    for kind, message in st.session_state.pop("flash", []):
        getattr(st, kind)(message)


def cached(name: str, session: TreeSession, build, extra=None):
    """Rebuild a result only when the tree (or `extra`, such as the names) has changed."""
    key = f"cache_{name}"
    stored = st.session_state.get(key)
    if stored is None or stored[0] != (id(session), session.version, extra):
        stored = ((id(session), session.version, extra), build())
        st.session_state[key] = stored
    return stored[1]


PICTURES_KEPT = 12


def picture_of(session: TreeSession):
    """The tree picture, drawn only once for each distinct tree.

    Drawing is the slowest part of the app (the library lays out every box and
    shrinks the font until nothing overlaps). The original tree in step 3, the
    current tree in step 4 and the saved trees in step 5 are often the same
    tree, and Undo brings back a tree drawn before, so pictures are kept by the
    tree's fingerprint, for this browser session only.
    """
    store = st.session_state.setdefault("picture_store", OrderedDict())
    key = session.fingerprint()
    if key in store:
        store.move_to_end(key)
    else:
        store[key] = session.picture()
        while len(store) > PICTURES_KEPT:
            store.popitem(last=False)
    return store[key]


def rows(count: int) -> str:
    return f"{count:,} row" if count == 1 else f"{count:,} rows"


def share(count: int, total: int) -> str:
    value = count / total
    return "under 1%" if 0 < value < 0.01 else f"{value:.0%}"


KIND_WORDS = {
    "split": "Split: can be pruned",
    "pruned": "Pruned: can be rebuilt",
    "leaf": "Final group (leaf)",
}


def tree_chart(session: TreeSession, viewer_key: str, prunable: bool = True) -> int | None:
    """The tree heading, download button and picture with smooth zoom.

    Returns the clicked node (used for pruning when prunable is True).
    """
    picture = picture_of(session)
    title, button = st.columns([3, 1], vertical_alignment="bottom")
    title.subheader("The tree")
    button.download_button("Download tree picture (PNG)", picture.png,
                           file_name="decision_tree.png", mime="image/png", on_click="ignore",
                           use_container_width=True)
    st.caption("Scroll or use + and − to zoom, drag to move, Fit or double-click to see the "
               "whole tree.")
    st.caption("Click a node to select it. This will display options for pruning that node."
               if prunable else
               "Hover over a node to see its details. To prune or rebuild nodes, go to step 4.")
    table = session.node_table().set_index("Node")
    result_col = table.columns[5]
    boxes = []
    for node, (x0, y0, x1, y1) in picture.boxes.items():
        row = table.loc[node]
        boxes.append({
            "node": int(node), "x0": x0, "y0": y0, "x1": x1, "y1": y1,
            "tip": [f"Node {node} · {KIND_WORDS[session.node_kind(node)]}",
                    f"{row['Rows (train)']} training rows · {row[result_col]}",
                    row["Path from the top"]],
        })
    frame_height = int(min(700, max(340, 900 * picture.height / picture.width + 20)))
    last = st.session_state.get(viewer_key)  # the viewer's last click, kept by Streamlit
    node = tree_viewer(picture.png, picture.width, picture.height, boxes,
                       selected=last.get("node") if isinstance(last, dict) else None,
                       frame_height=frame_height, key=viewer_key)
    return node


def set_data(df: pd.DataFrame, name: str, val_df: pd.DataFrame | None = None) -> None:
    """Keep the loaded data. val_df: the user's own validation file, if any."""
    st.session_state["raw_df"] = df
    st.session_state["raw_val_df"] = val_df
    st.session_state["file_name"] = name
    for key in ("session", "suggestions"):
        st.session_state.pop(key, None)


def clear_data() -> None:
    for key in ("raw_df", "raw_val_df", "file_name", "file_id", "session", "suggestions"):
        st.session_state.pop(key, None)


def go_to(step: str) -> None:
    st.session_state["step"] = step


SCROLL_TO_TOP = """<script>
// Step {count}. Open the new step at its top, not where the last one was scrolled to.
const doc = window.parent.document;
for (const sel of ['[data-testid="stMain"]', 'section.main', '[data-testid="stAppViewContainer"]']) {{
  const el = doc.querySelector(sel);
  if (el) el.scrollTo({{top: 0, behavior: 'instant'}});
}}
window.parent.scrollTo({{top: 0, behavior: 'instant'}});
</script>"""


def scroll_to_top_on_new_step() -> None:
    """Streamlit keeps the scroll position when the page changes, so a step
    reached from a button at the bottom of the last one opened at its bottom."""
    step = st.session_state["step"]
    if st.session_state.get("shown_step") == step:
        return
    st.session_state["shown_step"] = step
    count = st.session_state["step_changes"] = st.session_state.get("step_changes", 0) + 1
    script = SCROLL_TO_TOP.format(count=count)
    if hasattr(st, "iframe"):  # Streamlit 1.5x and newer
        st.iframe(script, height=1)
    else:
        components.html(script, height=0)


# ---------- step 1: load data ----------

def choose_sheet(uploaded, key: str):
    """For an Excel file, let the user pick the sheet.

    Returns the sheet name, None for a CSV file, or False if the workbook
    cannot be read (the error is shown).
    """
    if not data_prep.is_excel(uploaded.name):
        return None
    try:
        sheets = data_prep.excel_sheets(uploaded)
    except ValueError as exc:
        st.error(str(exc))
        return False
    if len(sheets) == 1:
        return sheets[0]
    return st.selectbox("Sheet", sheets, key=f"{key}__{uploaded.name}_{uploaded.size}",
                        help="The workbook has several sheets. Choose the one with the data.")


SPLIT_MODES = {
    "one": "One file: the app sets part of it aside to check the tree (validation)",
    "two": "Two files: my own training file and validation file",
}


def read_upload(uploaded, key: str):
    """Read an uploaded CSV or Excel file. Returns (data, name, file id) or None."""
    if uploaded is None:
        return None
    sheet = choose_sheet(uploaded, key)
    if sheet is False:
        return None
    try:
        df = data_prep.read_table(uploaded, uploaded.name, sheet)
    except ValueError as exc:
        st.error(f"{uploaded.name}: {exc}")
        return None
    name = uploaded.name + (f" (sheet {sheet})" if sheet else "")
    return df, name, (uploaded.name, uploaded.size, sheet)


def step_load() -> None:
    st.header("1. Load data")
    st.write("Upload a CSV or Excel (.xlsx) file where each row represents a record, and each "
             "column represents a variable. Be sure to include the target column you want the "
             "tree to predict. The first row of your uploaded file must contain the column "
             "headers.")
    st.caption("The file is processed only by this app, on the computer or server running it. "
               "It is kept in memory and not saved to disk or sent anywhere else.")

    mode = st.radio("How will you provide the training and validation data?", list(SPLIT_MODES),
                    format_func=SPLIT_MODES.get, key="split_mode", on_change=clear_data,
                    help="Training rows build the tree; validation rows are kept aside to check "
                         "how well it works on data it has not seen.")

    if mode == "one":
        uploaded = st.file_uploader("Upload a CSV or Excel file", type=data_prep.FILE_TYPES,
                                    key="upload")
        loaded = read_upload(uploaded, "upload_sheet")
        if loaded and st.session_state.get("file_id") != loaded[2]:
            set_data(loaded[0], loaded[1])
            st.session_state["file_id"] = loaded[2]

        with st.expander("No file at hand? Try a sample"):
            sample = st.selectbox("Sample file", list(SAMPLE_FILES), key="sample_choice")
            if st.button("Load sample", key="load_sample"):
                set_data(data_prep.read_csv(SAMPLES / SAMPLE_FILES[sample]), SAMPLE_FILES[sample])
                st.session_state["file_id"] = ("sample", sample)
    else:
        st.caption("Both files need the same columns, including the target. The tree is built "
                   "from the training file and checked on the validation file.")
        left, right = st.columns(2)
        with left:
            train_up = st.file_uploader("Training data (CSV or Excel)",
                                        type=data_prep.FILE_TYPES, key="upload_train")
            train = read_upload(train_up, "train_sheet")
        with right:
            val_up = st.file_uploader("Validation data (CSV or Excel)",
                                      type=data_prep.FILE_TYPES, key="upload_val")
            val = read_upload(val_up, "val_sheet")
        if train and val:
            file_id = (train[2], val[2])
            if st.session_state.get("file_id") != file_id:
                try:
                    data_prep.combine_train_validation(train[0], val[0])  # check the columns
                except ValueError as exc:
                    st.error(str(exc))
                    return
                set_data(train[0], f"{train[1]} + {val[1]}", val[0])
                st.session_state["file_id"] = file_id
        elif train or val:
            st.info("Upload the other file too.")

    df = st.session_state.get("raw_df")
    if df is None:
        return
    val_df = st.session_state.get("raw_val_df")
    if val_df is None:
        st.success(f"Loaded **{st.session_state['file_name']}**: {len(df):,} rows, "
                   f"{len(df.columns)} columns.")
    else:
        st.success(f"Loaded **{st.session_state['file_name']}**: {len(df):,} training rows and "
                   f"{len(val_df):,} validation rows, {len(df.columns)} columns.")
    st.subheader("First rows" if val_df is None else "First rows of the training file")
    st.dataframe(df.head(20), hide_index=True)
    st.subheader("Columns")
    report = data_prep.analyse_columns(df, None)
    st.dataframe(report.summary_table(df), hide_index=True)
    st.button("Next: set up and train", type="primary", on_click=go_to, args=(STEPS[1],))


# ---------- step 2: set up and train ----------

MODEL_LABELS = {
    "classifier": "Classifier: predicts a category (for example yes/no, a product type)",
    "regressor": "Regressor: predicts a number (for example a price or an amount)",
}
CRITERIA = {
    "classifier": ["entropy", "gini", "log_loss"],
    "regressor": ["squared_error", "friedman_mse", "absolute_error", "poisson"],
}
# What each split quality measure means, in plain words: (name, explanation).
CRITERION_INFO = {
    "gini": (
        "Gini impurity",
        "Measures how mixed the classes are in a group: the chance that two rows picked at "
        "random from the group belong to different classes. A good split makes groups that "
        "are each mostly one class. Slightly faster than entropy; the trees are usually very "
        "similar."),
    "entropy": (
        "Entropy (information gain)",
        "Measures how much uncertainty about the class is left in a group. A good split "
        "removes the most uncertainty (the information gain)."),
    "log_loss": (
        "Log loss",
        "The error of the group's class probabilities. For decision trees it picks exactly "
        "the same splits as entropy, so the tree is the same; it is listed for completeness."),
    "squared_error": (
        "Squared error (variance)",
        "Measures how far the target values in a group are from the group's average, with "
        "large differences counting heavily. Each final group predicts its average. The "
        "standard choice. A few extreme values can pull the splits towards them."),
    "friedman_mse": (
        "Friedman's squared error",
        "Squared error with an adjustment (by Jerome Friedman) that prefers splits whose two "
        "groups have clearly different averages and similar sizes. Each final group predicts "
        "its average. Usually gives the same or a very similar tree to squared error."),
    "absolute_error": (
        "Absolute error (median)",
        "Measures how far the target values in a group are from the group's median, without "
        "squaring. Each final group predicts its median. Much less affected by extreme values "
        "(for example a few very large amounts), but slower to train on large data."),
    "poisson": (
        "Poisson deviance",
        "Made for counts, such as the number of claims, visits or defects. Measures error "
        "the way a Poisson (count) model does, so groups with small and large counts are "
        "judged fairly. Each final group predicts its average. The target must have no "
        "negative values and must not be all zero."),
}
CRITERION_ADVICE = {
    "classifier": "Not sure? Keep **entropy** (the default). Gini gives very similar trees; "
                  "log loss gives the same tree as entropy. Split suggestions in step 4 use "
                  "the measure chosen here unless you change it there.",
    "regressor": "Not sure? Keep **squared error** (the default). Choose **absolute error** if "
                 "the target has a few extreme values, and **poisson** if the target is a "
                 "count. Friedman's squared error usually gives the same tree as squared error.",
}

MAX_FEATURES = {
    "All variables (default)": None,
    "Half of the variables": 0.5,
    "Square root of the number of variables": "sqrt",
    "Log2 of the number of variables": "log2",
}


def tree_params(settings: dict) -> dict:
    """Turn the screen's settings into the library's tree parameters."""
    params = {
        "max_depth": settings["max_depth"],
        "min_samples_leaf": settings["min_leaf_pct"] / 100,
        "criterion": settings["criterion"],
        "splitter": settings["splitter"],
        "max_features": MAX_FEATURES[settings["max_features"]],
        "min_impurity_decrease": float(settings["min_impurity_decrease"]),
        "ccp_alpha": float(settings["ccp_alpha"]),
        "random_state": int(settings["random_state"]),
    }
    if settings["min_split_pct"]:
        params["min_samples_split"] = settings["min_split_pct"] / 100
    if settings["max_leaf_nodes"]:
        params["max_leaf_nodes"] = int(settings["max_leaf_nodes"])
    return params


def train_tree(settings: dict) -> None:
    ss = st.session_state
    try:
        data, validation_rows = ss["raw_df"], None
        if ss.get("raw_val_df") is not None:
            data, validation_rows = data_prep.combine_train_validation(ss["raw_df"],
                                                                       ss["raw_val_df"])
        prepared = data_prep.prepare(
            data, settings["target"], settings["model_type"], settings["numeric"],
            settings["text"], val_fraction=settings["val_pct"] / 100,
            drop_blank_rows=settings["drop_blanks"], validation_rows=validation_rows,
        )
        params = tree_params(settings)
        with st.spinner("Training the tree..."):
            ss["session"] = TreeSession(prepared, params)
            ss["session"].data_name = ss.get("file_name", "")
    except ValueError as exc:
        flash("error", str(exc))
        return
    ss.pop("suggestions", None)
    removed = (f" {rows(prepared.rows_removed)} with blank values "
               f"{'was' if prepared.rows_removed == 1 else 'were'} removed."
               if prepared.rows_removed else "")
    flash("success", f"Tree trained on {rows(len(prepared.train_data))}, checked on "
                     f"{len(prepared.val_data):,} validation rows.{removed}")
    go_to(STEPS[2])


def step_setup() -> None:
    st.header("2. Set up and train")
    df = st.session_state.get("raw_df")
    if df is None:
        st.info("Load your data first (step 1).")
        return
    val_df = st.session_state.get("raw_val_df")

    columns = list(df.columns)
    target = st.selectbox("Which column should the tree predict?", columns,
                          index=len(columns) - 1, key="target",
                          help="This is the target. Every other usable column can help predict it.")
    report = data_prep.analyse_columns(df, target)
    suggested = data_prep.suggest_model_type(df[target])
    model_type = st.radio(
        "What kind of prediction is it?", list(MODEL_LABELS), format_func=MODEL_LABELS.get,
        index=list(MODEL_LABELS).index(suggested), key=f"model_type__{target}",
        help="Chosen automatically from the target column. Change it if it is wrong.")

    st.subheader("Columns the tree can use")
    st.caption("Remove any column that you do not want to use as an independent variable.")
    numeric = st.multiselect("Numeric columns", report.numeric, default=report.numeric,
                             key=f"numeric_cols__{target}")
    text = st.multiselect(
        "Text columns to convert", report.text, default=report.text, key=f"text_cols__{target}",
        help="Each value becomes its own 0/1 column, for example 'region = North'. Only text "
             f"columns with up to {data_prep.MAX_CATEGORIES} different values can be converted.")
    if report.unusable:
        st.caption("Left out: " + "; ".join(f"**{c}** ({why})" for c, why in report.unusable.items()))

    chosen = numeric + text
    drop_blanks = True
    if chosen:
        both = df if val_df is None else pd.concat([df, val_df[list(df.columns)]])
        blank = both[chosen + [target]].replace([float("inf"), float("-inf")], pd.NA).isna()
        blank_rows = int(blank.any(axis=1).sum())
        if blank_rows:
            drop_blanks = st.checkbox(
                f"Remove the {rows(blank_rows)} with blank values in these columns "
                f"({share(blank_rows, len(both))} of the data)", value=True, key="drop_blanks",
                help="The tree cannot use rows with blanks. Untick to see which columns cause "
                     "them; you can then leave those columns out instead.")

    if val_df is None:
        val_pct = st.slider("Share of rows kept aside to check the tree (validation)", 10, 40, 20,
                            5, format="%d%%", key="val_pct",
                            help="These rows are not used for training. The scores on them show "
                                 "how well the tree works on data it has not seen.")
    else:
        val_pct = 20  # not used: the user's own validation file is used
        st.info(f"The tree is checked on your validation file ({rows(len(val_df))}).")

    st.subheader("Tree settings")
    with st.container():
        max_depth = st.slider("Maximum depth (levels of the tree)", 1, 8, 3, key="max_depth",
                              help="Deeper trees fit the data more closely but are harder to "
                                   "read. Zoom into the picture to read deep trees.")
        min_leaf_pct = st.slider(
            "Smallest group size", 1, 20, 5, format="%d%%", key="min_leaf_pct",
            help="Every final group must hold at least this share of the training rows.")
        pick, explain = st.columns([3, 1], vertical_alignment="bottom")
        criterion = pick.selectbox(
            "Split quality measure", CRITERIA[model_type], key=f"criterion__{model_type}",
            format_func=lambda c: f"{CRITERION_INFO[c][0]} ({c})",
            help="How the tree decides which split is best at each step. Every option looks "
                 "for splits that make the groups as alike as possible inside; they differ in "
                 "how they measure it.")
        with explain.popover("What do these mean?", use_container_width=True):
            st.markdown("**Split quality measures**")
            st.caption("At each step the tree tries every possible split and keeps the one "
                       "that makes the groups most alike inside. The measure decides what "
                       "\"alike\" means.")
            for option in CRITERIA[model_type]:
                label, explanation = CRITERION_INFO[option]
                st.markdown(f"**{label}** (`{option}`): {explanation}")
            st.info(CRITERION_ADVICE[model_type])
        st.caption(f"**{CRITERION_INFO[criterion][0]}:** {CRITERION_INFO[criterion][1]}")

    with st.expander("More tree settings"):
        st.caption("Optional. The defaults leave the tree unchanged.")
        a, b = st.columns(2)
        min_split_pct = a.slider(
            "Smallest group that may be split", 0, 50, 0, format="%d%%", key="min_split_pct",
            help="A node is split only if it holds at least this share of the training rows. "
                 "0% means no limit.")
        max_leaf_nodes = b.number_input(
            "Maximum number of final groups", min_value=0, max_value=256, value=0, step=1,
            key="max_leaf_nodes",
            help="The tree stops growing when it has this many final groups (leaves), keeping "
                 "the most useful splits. 0 means no limit.")
        min_impurity_decrease = a.number_input(
            "Minimum improvement for a split", min_value=0.0, value=0.0, step=0.001,
            format="%.4f", key="min_impurity_decrease",
            help="A split is made only if it improves the split quality measure by at least "
                 "this much. The scale depends on the measure and, for regression, on the "
                 "target's units. 0 means no limit.")
        ccp_alpha = b.number_input(
            "Cost-complexity pruning strength", min_value=0.0, value=0.0, step=0.001,
            format="%.4f", key="ccp_alpha",
            help="Automatic pruning after training: larger values remove more branches that add "
                 "little. 0 means no automatic pruning.")
        max_features = a.selectbox(
            "Variables considered at each split", list(MAX_FEATURES), key="max_features",
            help="Considering fewer variables at each split makes the tree less tied to the "
                 "training data, but the result then depends on the random seed.")
        splitter = b.selectbox(
            "How split points are chosen", ["best", "random"], key="splitter",
            format_func={"best": "Best split point (default)",
                         "random": "Best of random split points"}.get,
            help="'Best' tries every split point. 'Random' tries random split points, which is "
                 "faster and less tied to the training data; the result depends on the seed.")
        random_state = a.number_input(
            "Random seed", min_value=0, value=42, step=1, key="random_state",
            help="Training with the same data, settings and seed always gives the same tree.")

    if st.session_state.get("session") is not None:
        st.warning("Training again replaces the current tree and its edits.")
    settings = {"target": target, "model_type": model_type, "numeric": numeric, "text": text,
                "drop_blanks": drop_blanks, "val_pct": val_pct, "max_depth": max_depth,
                "min_leaf_pct": min_leaf_pct, "criterion": criterion,
                "min_split_pct": min_split_pct, "max_leaf_nodes": max_leaf_nodes,
                "min_impurity_decrease": min_impurity_decrease, "ccp_alpha": ccp_alpha,
                "max_features": max_features, "splitter": splitter,
                "random_state": random_state}
    st.button("Train the tree", type="primary", on_click=train_tree, args=(settings,),
              disabled=not chosen)
    if not chosen:
        st.caption("Choose at least one column to train.")


# ---------- steps 3 and 4: view, prune and rebuild ----------

def do_prune(key: str) -> None:
    prune_node(st.session_state[key])


def score_change(before, after) -> str:
    """ "validation accuracy 0.769 → 0.762", or "validation accuracy stays 0.769"."""
    label = "validation " + ("accuracy" if before.name == "Accuracy" else before.name)
    if abs(after.validation - before.validation) < 1e-12:
        return f"{label} stays {after.validation:.3f}"
    return f"{label} {before.validation:.3f} → {after.validation:.3f}"


def prune_node(node: int) -> None:
    session = st.session_state["session"]
    p = session.prepared
    before = (session.predict(p.X_train), session.predict(p.X_val), session.scores())
    try:
        session.prune(node)
    except ValueError as exc:
        flash("error", str(exc))
        return
    st.session_state.pop("suggestions", None)
    changed_train = int((session.predict(p.X_train) != before[0]).sum())
    changed_val = int((session.predict(p.X_val) != before[1]).sum())
    scores = score_change(before[2], session.scores())
    if changed_train == 0 and changed_val == 0:
        text = (f"Pruned node {node}. No prediction changed: every final group below node "
                f"{node} already predicted the same "
                f"{'class' if session.is_classifier else 'value'}, so the scores stay the same "
                f"({scores}). The tree is simpler, with fewer final groups.")
    else:
        text = (f"Pruned node {node}. The prediction changed for {rows(changed_train)} out of "
                f"{len(p.X_train):,} training rows and {rows(changed_val)} out of "
                f"{len(p.X_val):,} validation rows ({scores}).")
    # Shown next to the prune buttons, where the user is looking (a message at
    # the top of the page is out of view after scrolling down to the tree).
    st.session_state["prune_note"] = (session.version, text)


def show_prune_note(session: TreeSession) -> None:
    note = st.session_state.get("prune_note")
    if note and note[0] == session.version:
        st.success(note[1])


def suggestion_keys(session: TreeSession) -> tuple[str, str]:
    """Widget keys of the suggestion settings for this trained tree."""
    tag = f"{session.prepared.model_type}_{id(session._original)}"
    return f"keep__sugg_criterion__{tag}", f"keep__sugg_leaf__{tag}"


def suggestion_settings(session: TreeSession) -> tuple[str, float]:
    """The split measure and minimum group share chosen for suggestions."""
    crit_key, leaf_key = suggestion_keys(session)
    criterion = st.session_state.get(crit_key) or session.params.get("criterion")
    leaf_pct = st.session_state.get(leaf_key, 5)
    return criterion, leaf_pct / 100


def suggest_for(node: int, version: int) -> None:
    """From a click: select the node in the rebuild list and get its suggestions."""
    session = st.session_state["session"]
    st.session_state[f"rebuild_node__{version}"] = node
    st.session_state[f"suggest_vars__{version}"] = list(session.prepared.spec.feature_names)
    do_suggest(f"rebuild_node__{version}", f"suggest_vars__{version}")


def do_suggest(node_key: str, vars_key: str) -> None:
    session = st.session_state["session"]
    node = st.session_state[node_key]
    try:
        criterion, leaf_share = suggestion_settings(session)
        with st.spinner("Finding the best splits..."):
            table = session.suggest(node, st.session_state[vars_key], criterion, leaf_share)
        st.session_state["suggestions"] = {"node": node, "version": session.version,
                                           "table": table}
    except ValueError as exc:
        flash("error", str(exc))


def show_suggestion_settings(session: TreeSession):
    """How the library ranks suggestions: the tree's own measure and 5% unless changed."""
    crit_key, leaf_key = suggestion_keys(session)
    options = CRITERIA[session.prepared.model_type]
    tree_criterion = session.params.get("criterion", options[0])
    if st.session_state.get(crit_key) not in options:
        st.session_state[crit_key] = tree_criterion
    st.session_state.setdefault(leaf_key, 5)
    criterion, leaf_share = suggestion_settings(session)
    same = criterion == tree_criterion
    st.caption(f"Suggestions are ranked by **{CRITERION_INFO[criterion][0]}**"
               f"{' (the same as the tree)' if same else ''} and need at least "
               f"**{leaf_share:.0%}** of the node's rows on each side.")
    settings_col, button_col, _ = st.columns([1.3, 1, 3], vertical_alignment="center")
    with settings_col.popover("Suggestion settings", use_container_width=True):
        st.selectbox(
            "Split quality measure for suggestions", options, key=crit_key,
            format_func=lambda c: f"{CRITERION_INFO[c][0]} ({c})"
            + (" - same as the tree" if c == tree_criterion else ""),
            help="By default the library ranks splits with the measure the tree was trained "
                 "with. A different measure is allowed; the rebuilt node then reports its "
                 "impurity in that measure, unlike the rest of the tree.")
        st.slider("Smallest group on each side of a split", 1, 40, key=leaf_key,
                  format="%d%%",
                  help="Each side of a suggested split must hold at least this share of the "
                       "node's training rows. The library's default is 5%.")
    return button_col


def do_rebuild(feature_key: str) -> None:
    session = st.session_state["session"]
    node = st.session_state["suggestions"]["node"]
    feature = st.session_state[feature_key]
    try:
        session.rebuild(node, feature)
        flash("success", f"Rebuilt node {node} with a split on '{feature}'.")
    except ValueError as exc:
        flash("error", str(exc))
    st.session_state.pop("suggestions", None)


def do_undo() -> None:
    label = st.session_state["session"].undo()
    st.session_state.pop("suggestions", None)
    flash("info", f"Undid: {label}")


def do_reset() -> None:
    st.session_state["session"].reset()
    st.session_state.pop("suggestions", None)
    flash("info", "Back to the original trained tree. Use Undo to return to your edits.")


def do_save(name_key: str) -> None:
    saved = st.session_state.setdefault("saved_trees", {})
    name = (st.session_state.get(name_key) or "").strip() or f"Tree {len(saved) + 1}"
    if name == CURRENT or name in saved:
        flash("error", f"The name '{name}' is already used. Choose another name.")
        return
    saved[name] = st.session_state["session"].frozen_copy(name)
    flash("success", f"Saved the tree as '{name}'. Find it in step 5.")


def do_delete_saved(name: str) -> None:
    st.session_state.get("saved_trees", {}).pop(name, None)
    flash("info", f"Deleted the saved tree '{name}'.")


def do_open_saved(name: str) -> None:
    saved = st.session_state["saved_trees"][name]
    old = st.session_state.get("session")
    session = saved.frozen_copy(CURRENT)
    session.version = (old.version + 1) if old is not None else saved.version + 1
    session.log = list(saved.log) + [f"Opened the saved tree '{name}'."]
    st.session_state["session"] = session
    st.session_state.pop("suggestions", None)
    flash("info", f"Opened '{name}' as the current tree. The saved copy is unchanged.")


def show_comparison(editing: bool) -> None:
    """The current tree and the saved trees side by side."""
    trees = all_trees()
    if len(trees) < 2:
        return
    st.markdown("**Compare trees**")
    table = evaluation.compare_trees(trees)
    config = {c: st.column_config.NumberColumn(format="%.3f") for c in table.columns
              if c.startswith(("Accuracy", "Balanced", "R²"))}
    config.update({c: st.column_config.NumberColumn(format="%.2f") for c in table.columns
                   if c.startswith("RMSE")})
    st.dataframe(table, hide_index=True, column_config=config)
    best = evaluation.best_tree(table)
    if best:
        st.caption(f"Best validation score: **{best}**. Validation rows were not used to "
                   "build the trees, so this is the fairest comparison; a much higher training "
                   "score than validation score is a sign of overfitting. Fewer final groups "
                   "means simpler rules.")
    else:
        st.caption("Compare scores only between trees that predict the same target from the "
                   "same data; otherwise the scores measure different things.")


def show_saved_trees(editing: bool) -> None:
    saved = st.session_state.get("saved_trees", {})
    if not saved:
        return
    if editing:
        show_comparison(editing)
    st.markdown("**Saved trees**")
    for name, tree in saved.items():
        p = tree.prepared
        cols = st.columns([3, 1, 1] if editing else [4, 1], vertical_alignment="center")
        cols[0].write(f"**{name}**: predicts {p.target}, {tree.leaf_count()} final groups, "
                      f"{len(tree.ops)} edit{'s' if len(tree.ops) != 1 else ''}")
        if editing:
            cols[1].button("Open for editing", key=f"open_saved__{name}",
                           on_click=do_open_saved, args=(name,))
        cols[-1].button("Delete", key=f"delete_saved__{name}{'_e' if editing else ''}",
                        on_click=do_delete_saved, args=(name,))


def show_class_evaluation(session: TreeSession) -> None:
    """Confusion matrix and per-class scores: accuracy alone hides weak classes."""
    with st.expander("More evaluation metrics: Precision, Recall, F1 and Confusion Matrix"):
        part = st.radio("Rows", ["validation", "train"], horizontal=True,
                        key="eval_part", format_func={"validation": "Validation rows",
                                                      "train": "Training rows"}.get)
        balanced = evaluation.balanced_accuracy(session, part)
        st.metric("Balanced accuracy", f"{balanced:.3f}",
                  help="The average of the recall of each class. Unlike accuracy, it is not "
                       "flattered by a common class: a tree that always predicts the most "
                       "common class scores 1 ÷ number of classes.")
        st.markdown("**Scores per class**")
        st.dataframe(evaluation.class_scores(session, part), hide_index=True,
                     column_config={c: st.column_config.NumberColumn(format="%.3f")
                                    for c in ("Precision", "Recall", "F1")})
        st.markdown("**Confusion matrix** (number of rows; actual class in each row, "
                    "predicted class in each column)")
        st.dataframe(evaluation.confusion(session, part))
        st.caption("Precision: of the rows predicted as a class, the share that really are. "
                   "Recall: of the rows that really are a class, the share the tree finds. "
                   "F1 balances the two. In the confusion matrix, the diagonal holds correct "
                   "predictions; every other cell is a mistake (actual class in the row, "
                   "predicted class in the column).")


def leaf_table_config(table: pd.DataFrame) -> dict:
    config = {}
    for col in table.columns:
        if "rate" in col or "Share" in col or "Cumulative" in col:
            config[col] = st.column_config.NumberColumn(format="percent")
        elif "Lift" in col or "lift" in col:
            config[col] = st.column_config.NumberColumn(format="%.2f")
        elif col.startswith("Mean "):
            config[col] = st.column_config.NumberColumn(format="%.4g")
    return config


def show_leaf_summary(session: TreeSession) -> None:
    st.subheader("Final groups (leaf summary with lift)")
    focus = None
    if session.is_classifier:
        options = evaluation.classes(session)
        default = evaluation.default_focus(session)
        key = f"keep__focus__{session.prepared.target}"
        if st.session_state.get(key) not in options:
            st.session_state[key] = default
        focus = st.selectbox("Class to look at", options, key=key,
                             help="Rates and lift are worked out for this class. The default "
                                  "is the least common class, usually the one of interest.")
    table = evaluation.leaf_summary(session, focus)
    st.caption(evaluation.overall_line(session, focus) + " **Lift** = the group's "
               + ("rate" if session.is_classifier else "mean") + " ÷ the overall "
               + ("rate" if session.is_classifier else "mean")
               + ": 2.0 means twice the overall level, 0.5 half. Groups are sorted by lift "
                 "on the training rows; similar lift on the validation rows means the group "
                 "holds up on new data.")
    st.dataframe(table, hide_index=True, column_config=leaf_table_config(table))


def show_scores(session: TreeSession) -> None:
    now, first = session.scores(), session.original_scores
    cols = st.columns(4 if now.extra_name else 2)

    def delta(new, old):
        change = new - old
        if abs(change) < 1e-12:
            return None
        return f"{change:+.3f} vs original"

    cols[0].metric(f"{now.name} (training)", f"{now.train:.3f}", delta(now.train, first.train))
    cols[1].metric(f"{now.name} (validation)", f"{now.validation:.3f}",
                   delta(now.validation, first.validation))
    if now.extra_name:
        cols[2].metric(f"{now.extra_name} (training)", f"{now.extra_train:.2f}",
                       delta(now.extra_train, first.extra_train), delta_color="inverse")
        cols[3].metric(f"{now.extra_name} (validation)", f"{now.extra_validation:.2f}",
                       delta(now.extra_validation, first.extra_validation), delta_color="inverse")
    help_text = ("Accuracy is the share of rows predicted correctly." if session.is_classifier else
                 "R² is the share of variation explained (1 is perfect). RMSE is the typical "
                 "error, in the target's units (lower is better).")
    st.caption(help_text + " Validation scores show how the tree does on rows it was not "
               "trained on.")


SUGGESTION_COLUMNS = {
    "Feature Name": "Variable",
    "Threshold": "Split at",
    "Information_gain": "Information gain",
    "Impurity_Reduction": "Error reduction",
    "Samples at root node": "Rows in node",
    "Left Node Samples": "Rows going left (<=)",
    "left Node Samples": "Rows going left (<=)",
    "Right Node Samples": "Rows going right (>)",
}


def rows_label(session: TreeSession):
    """Dropdown label for a node: "Node 7: 46 training rows"."""
    counts = session.node_table().set_index("Node")["Rows (train)"].astype(int).to_dict()
    return lambda node: f"Node {node}: {rows(counts[node]).replace('row', 'training row')}"


def selected_node_panel(session: TreeSession, node: int | None, version: int) -> None:
    """What the user can do with the node they clicked."""
    if node is None:
        st.markdown("**Selected node**")
        st.caption("Click a node in the tree above to select it. The options for that node "
                   "appear here.")
        return
    st.markdown(f"**Selected: {rows_label(session)(node)}**")
    kind = session.node_kind(node)
    if kind == "split":
        st.caption("Pruning removes everything below this node, so it becomes a final "
                   "group.")
        if session.is_classifier:
            below = session.classes_below(node)
            if len(below) == 1:
                st.caption(f"Every final group below this node predicts "
                           f"**{next(iter(below))}**, so pruning it will not change any "
                           "prediction or score. It only makes the tree simpler.")
        st.button(f"Prune node {node}", type="primary", on_click=prune_node, args=(node,),
                  key=f"prune_clicked__{version}_{node}")
    elif kind == "pruned":
        criterion, leaf_share = suggestion_settings(session)
        st.caption("This node was pruned. Get split suggestions to rebuild it; they appear "
                   f"below this section. They are ranked by {CRITERION_INFO[criterion][0]} "
                   f"with at least {leaf_share:.0%} of the node's rows on each side (change "
                   "this in Suggestion settings below).")
        st.button(f"Get suggestions for node {node}", type="primary", on_click=suggest_for,
                  args=(node, version), key=f"suggest_clicked__{version}_{node}")
    else:
        st.caption("This is a final group (leaf) of the original tree: there is nothing "
                   "below it to prune.")


def step_original() -> None:
    st.header("3. View original tree")
    session: TreeSession | None = st.session_state.get("session")
    if session is None:
        st.info("Train a tree first (step 2).")
        return
    view = session.original_view()
    st.caption("The tree as trained in step 2. It does not change when you prune or rebuild "
               "nodes in step 4.")

    show_scores(view)
    if view.is_classifier:
        show_class_evaluation(view)
    tree_chart(view, "tree_viewer_original", prunable=False)

    st.subheader("Details for each Node of the tree")
    st.dataframe(view.node_table(), hide_index=True)
    show_leaf_summary(view)
    st.button("Next: prune nodes and rebuild tree", type="primary", on_click=go_to,
              args=(STEPS[3],))


def pick_suggestion(table_key: str, feature_key: str, features: list) -> None:
    """A row clicked in the suggestions table chooses that split."""
    state = st.session_state.get(table_key)
    chosen = state["selection"]["rows"] if state else []
    if chosen:
        st.session_state[feature_key] = features[chosen[0]]


def choose_from_list(session: TreeSession, v: int) -> None:
    """Prune a node picked from a list instead of the picture."""
    st.markdown("**Or choose from a list**")
    st.caption("Pruning removes everything below a node, so the node becomes a final group.")
    prunable = session.prunable_nodes()
    if prunable:
        st.selectbox("Node to prune", prunable, format_func=rows_label(session),
                     key=f"prune_node__{v}")
        st.button("Prune this node", on_click=do_prune, args=(f"prune_node__{v}",))
    else:
        st.info("No node can be pruned: the tree has no splits left.")


def rebuild_section(session: TreeSession, v: int) -> None:
    """Get split suggestions for a pruned node (full width, under the two parts above)."""
    st.markdown("**Rebuild a pruned node**")
    st.caption("Ask the library for the best splits for a pruned node, then rebuild it with the "
               "one you choose. A rebuilt node gets one new split.")
    rebuildable = session.rebuildable_nodes()
    if not rebuildable:
        st.info("Prune a node first. Only nodes that split in the original tree can be rebuilt.")
        return
    node_col, vars_col = st.columns([1, 2], gap="large")
    node_col.selectbox("Pruned node", rebuildable, format_func=rows_label(session),
                       key=f"rebuild_node__{v}")
    features = session.prepared.spec.feature_names
    vars_col.multiselect("Variables to try", features, default=features,
                         key=f"suggest_vars__{v}")
    button_col = show_suggestion_settings(session)
    button_col.button("Get suggestions", on_click=do_suggest, type="primary",
                      args=(f"rebuild_node__{v}", f"suggest_vars__{v}"),
                      use_container_width=True)


def step_prune() -> None:
    st.header("4. Prune nodes and rebuild tree")
    session: TreeSession | None = st.session_state.get("session")
    if session is None:
        st.info("Train a tree first (step 2).")
        return

    show_scores(session)
    if session.is_classifier:
        show_class_evaluation(session)

    v = session.version
    clicked = tree_chart(session, f"tree_viewer__{v}")

    # One section: the clicked node on the left, the same actions from a list on the right.
    with st.container(border=True):
        show_prune_note(session)
        left, right = st.columns(2, gap="large")
        with left:
            selected_node_panel(session, clicked, v)
        with right:
            choose_from_list(session, v)
        st.divider()
        rebuild_section(session, v)

    found = st.session_state.get("suggestions")
    node = st.session_state.get(f"rebuild_node__{v}")
    if found and found["node"] == node and found["version"] == session.version:
        st.markdown(f"**Suggested splits for node {node}** (best first)")
        table = found["table"]
        view = table[[c for c in SUGGESTION_COLUMNS if c in table.columns]].rename(
            columns=SUGGESTION_COLUMNS)
        split_features = list(table["Feature Name"])
        table_key, feature_key = f"sugg_table__{v}_{node}", f"rebuild_feature__{v}_{node}"
        st.caption("Click a row to choose that split, or choose it from the list below. The "
                   "best split is chosen at first.")
        st.dataframe(view, hide_index=True, key=table_key, selection_mode="single-row",
                     on_select=lambda: pick_suggestion(table_key, feature_key, split_features))
        pick, go = st.columns([2, 1], vertical_alignment="bottom")
        pick.selectbox("Split to use", split_features, key=feature_key)
        go.button("Rebuild node with this split", type="primary", on_click=do_rebuild,
                  args=(feature_key,))

    st.divider()
    undo_col, reset_col, _ = st.columns([1, 1, 2])
    undo_col.button(f"Undo: {session.last_change}" if session.can_undo else "Undo",
                    on_click=do_undo, disabled=not session.can_undo)
    reset_col.button("Reset to original tree", on_click=do_reset)
    with st.expander("History of changes"):
        for line in session.log:
            st.write(f"- {line}")

    st.subheader("Save and manage trees")
    st.caption("Enter a name to save the current tree. Saved trees remain available in Step 5 "
               "for download, scoring new data, and comparison with other saved trees, "
               "regardless of any subsequent edits or retraining.")
    saved = st.session_state.setdefault("saved_trees", {})
    name_col, button_col = st.columns([2, 1], vertical_alignment="bottom")
    name_col.text_input("Name for this tree", key=f"save_name__{v}",
                        placeholder=f"Tree {len(saved) + 1}", max_chars=40)
    button_col.button("Save this tree", on_click=do_save, args=(f"save_name__{v}",))
    show_saved_trees(editing=True)
    st.button("Next: saved trees & results", type="primary", on_click=go_to, args=(STEPS[4],))


# ---------- step 5: saved trees & results ----------

CURRENT = "Current tree"


def all_trees() -> dict:
    """The current tree and the saved ones, by name."""
    trees = {}
    if st.session_state.get("session") is not None:
        trees[CURRENT] = st.session_state["session"]
    trees.update(st.session_state.get("saved_trees", {}))
    return trees


def kept(key: str, default):
    """A widget key whose value survives moving between steps."""
    st.session_state.setdefault(key, default)
    return key


def naming_panel(choice: str, session: TreeSession) -> tuple[nm.Naming, dict]:
    """Inputs for the names of the new columns and of the downloaded files."""
    slug = f"{choice}"
    default = nm.default_naming(session)
    with st.expander("Export settings (configure the names of generated variables and "
                     "exported files)", expanded=False):
        st.caption("Rename anything before downloading. The names apply to the files for "
                   f"'{choice}'.")
        a, b, c = st.columns(3)
        prefix = a.text_input("Prefix for node columns", max_chars=20,
                              key=kept(f"keep__prefix__{slug}", default.prefix),
                              help="Each node gets a 0/1 column named prefix + node number. "
                                   "The library uses NO (NO0, NO1, ...).").strip()
        pad = b.checkbox("Zero-pad node numbers", key=kept(f"keep__pad__{slug}", False),
                         help=f"N01, N02, ... instead of N1, N2, ... (uses {default.width} "
                              "digits or more, so names sort in order).")
        leaf = c.text_input("Final group column", key=kept(f"keep__leaf__{slug}",
                                                           default.leaf)).strip()
        prediction = a.text_input("Prediction column",
                                  key=kept(f"keep__pred__{slug}", default.prediction)).strip()
        dataset = b.text_input("Train/validation column (scored training/validation data)",
                               key=kept(f"keep__dataset__{slug}", default.dataset)).strip()
        scored = c.text_input("Scored yes/no column (scored new data)",
                              key=kept(f"keep__scored__{slug}", default.scored)).strip()
        naming = nm.Naming(prefix=prefix, pad=pad, width=default.width, leaf=leaf,
                           prediction=prediction, scored=scored, dataset=dataset)
        nodes = sorted(n for n, _, _ in session._walk())
        st.caption("Node columns will be named " + ", ".join(naming.node(n) for n in nodes[:4])
                   + (f", ... {naming.node(nodes[-1])}" if len(nodes) > 4 else "") + ".")

        st.markdown("**File names**")
        f1, f2, f3 = st.columns(3)
        files = {
            "rules_txt": (f1, "Readable rules", ".txt", "decision_rules"),
            "rules_py": (f2, "Python rules", ".py", "decision_rules"),
            "labelled": (f3, "Scored training/validation data", ".csv",
                         "scored_training_validation_data"),
            "model": (f1, "Saved model", ".pkl", "jigyasa_tree_model"),
            "picture": (f2, "Tree picture", ".png", "decision_tree"),
            "scored": (f3, "Scored new data", ".csv", "scored_new_data"),
            "leaf_summary": (f1, "Leaf summary", ".csv", "leaf_summary"),
        }
        names = {}
        for key, (col, label, ext, base) in files.items():
            text = col.text_input(f"{label} ({ext})", key=kept(f"keep__file_{key}__{slug}", base))
            names[key] = nm.file_name(text, ext, base)
    return naming, names


def overwrite_warning(clash: list[str], prefix_hint: str, key: str, what: str,
                      where: str = 'under "Export settings"') -> bool:
    """Warn that new columns would replace existing ones. True if the user accepts."""
    shown = ", ".join(clash[:10]) + (f" and {len(clash) - 10} more" if len(clash) > 10 else "")
    st.warning(f"{what} already {'has a column' if len(clash) == 1 else 'has columns'} called "
               f"**{shown}**. The new columns would overwrite "
               f"{'it' if len(clash) == 1 else 'them'}. Choose a different prefix or name, "
               f"for example **{prefix_hint}**, {where}.")
    return st.checkbox("Overwrite these columns anyway", key=key)


def step_results() -> None:
    st.header("5. Saved trees & results")
    trees = all_trees()
    if not trees:
        st.info("Train a tree first (step 2).")
        return

    if st.session_state.get("keep__results_tree") not in trees:
        st.session_state["keep__results_tree"] = next(iter(trees))
    show_comparison(editing=False)
    choice = st.selectbox("Select a saved tree", list(trees), key="keep__results_tree",
                          help="The current tree, or a tree saved in step 4.")
    st.caption("Choose the saved tree you want to download, compare, or use for scoring new "
               "data.")
    if choice not in trees:
        choice = next(iter(trees))
    session = trees[choice]
    p = session.prepared
    st.caption(f"Predicts {p.target} ({p.model_type}) · {session.leaf_count()} final groups · "
               f"{len(session.ops)} edit{'s' if len(session.ops) != 1 else ''} · includes "
               "every edit made to it.")

    naming, files = naming_panel(choice, session)
    planned = nm.planned_columns(session, naming, "labelled")
    errors = nm.naming_errors(naming, planned)
    for error in errors:
        st.error(error)
    data_cols = list(p.train_data.columns)
    clash = nm.clashes(planned, data_cols)
    labelled_ok = not errors
    if clash and not errors:
        labelled_ok = overwrite_warning(clash, nm.free_prefix(data_cols), f"overwrite_lab__{choice}",
                                        "The training data")

    st.subheader("Export results")
    key = (naming, choice)
    c1, c2 = st.columns(2)
    with c1:
        st.download_button("Download decision rules (readable text)",
                           cached("rules", session, lambda: exports.readable_rules(session, naming),
                                  key) if not errors else b"",
                           file_name=files["rules_txt"], mime="text/plain", on_click="ignore",
                           disabled=bool(errors))
        st.caption("One IF ... THEN ... rule per final group, in plain words.")
        st.download_button("Download decision rules (Python code)",
                           cached("pyrules", session, lambda: exports.python_rules(session, naming),
                                  key) if not errors else b"",
                           file_name=files["rules_py"], mime="text/x-python", on_click="ignore",
                           disabled=bool(errors))
        st.caption(f"The library's rules, ready to run on a pandas DataFrame. They create the "
                   f"node columns ({naming.node(0)}, {naming.node(1)}, ...).")
        st.download_button("Download tree picture (PNG)",
                           picture_of(session).png,
                           file_name=files["picture"], mime="image/png", on_click="ignore")
    with c2:
        st.download_button("Download scored training/validation data (CSV)",
                           cached("labelled", session,
                                  lambda: exports.labelled_data(session, naming), key)
                           if labelled_ok else b"",
                           file_name=files["labelled"], mime="text/csv", on_click="ignore",
                           disabled=not labelled_ok)
        st.caption(f"The rows the tree was built and checked on (training and validation), "
                   f"with their real {session.prepared.target} next to the tree's "
                   f"{naming.prediction}, their final group ({naming.leaf}) and a 0/1 column "
                   "per node. For reviewing the tree.")
        st.download_button("Download saved model (.pkl)",
                           cached(f"model_{choice}", session, lambda: exports.model_file(session)),
                           file_name=files["model"], mime="application/octet-stream",
                           on_click="ignore")
        cls = "JigyasaTreeClassifier" if session.is_classifier else "JigyasaTreeRegressor"
        st.caption(f"Open it in Python with `{cls}.load(path)`. Model files can run code when "
                   "opened, so only open files from people you trust.")
        st.download_button("Download leaf summary with lift (CSV)",
                           cached(f"leaves_{choice}", session, lambda: evaluation.leaf_summary(
                               session, all_classes=True).to_csv(index=False).encode("utf-8")),
                           file_name=files["leaf_summary"], mime="text/csv", on_click="ignore")
        st.caption("Each final group's rule, size, " + ("rate and lift for every class"
                   if session.is_classifier else "mean target and lift") + ", sorted by lift.")

    score_section(trees, choice, naming, files["scored"])
    if st.session_state.get("saved_trees"):
        st.divider()
        show_saved_trees(editing=False)


def score_section(trees: dict, choice: str, naming: nm.Naming, file_name: str):
    """Score a new CSV with one or more trees; returns the uploaded data, if any."""
    st.subheader("Score new data")
    st.write("Upload a CSV or Excel file with the same columns as the training data (the target "
             "column is not needed). Choose which trees' rules to use: each tree adds its own "
             "columns.")
    st.info(
        "**Scored training/validation data or scored new data?**\n\n"
        "- **Scored training/validation data** (in Export results above) is the data the tree "
        "was **built from**: the training and validation rows loaded in step 1. Each row has "
        "its **real** target value next to the tree's prediction and final group, so you can "
        "see where the tree is right or wrong. Use it to **review** the tree.\n"
        "- **Scored new data** (here) is a **new** file you upload, such as new customers, "
        "this month's records or a test (holdout) file. The tree adds its prediction and final "
        "group to each row. If the file also has the target column, it is kept as it is and "
        "the app shows how well each tree predicts it. Use it to **apply** or **test** the "
        "tree on new cases.")
    new_file = st.file_uploader("New data (CSV or Excel)", type=data_prep.FILE_TYPES,
                                key="new_data")
    if new_file is None:
        return None
    sheet = choose_sheet(new_file, "new_data_sheet")
    if sheet is False:
        return None
    try:
        new_df = data_prep.read_table(new_file, new_file.name, sheet)
    except ValueError as exc:
        st.error(str(exc))
        return None

    picked = st.session_state.get("keep__score_trees")
    st.session_state["keep__score_trees"] = ([n for n in picked if n in trees]
                                             if picked is not None else [choice])
    chosen = st.multiselect("Trees to score with", list(trees), key="keep__score_trees")
    chosen = [name for name in chosen if name in trees]
    if not chosen:
        st.info("Choose at least one tree.")
        return new_df

    # One row of names per tree: the first uses the names chosen above.
    rows_ = []
    taken = set()
    for i, name in enumerate(chosen):
        if name == choice:
            n = naming
        else:
            n = nm.default_naming(trees[name], i if i else 1)
            if n.prefix in taken:
                free = nm.free_prefix(list(new_df.columns), taken | {naming.prefix})
                n = nm.Naming(prefix=free, width=n.width, leaf=f"{free}_leaf_node",
                              prediction=f"{free}_prediction", scored=f"{free}_scored")
        taken.add(n.prefix)
        rows_.append({"Tree": name, "Prefix": n.prefix, "Zero-pad": n.pad,
                      "Final group column": n.leaf, "Prediction column": n.prediction,
                      "Scored column": n.scored})
    st.caption("Names of the columns each tree adds. Edit them here; node columns are named "
               "prefix + node number.")
    table = st.data_editor(
        pd.DataFrame(rows_), hide_index=True, disabled=["Tree"],
        key="score_names__" + "|".join(chosen), width="stretch")

    jobs, plans, problems = [], {}, []
    for _, row in table.iterrows():
        tree = trees[row["Tree"]]
        n = nm.Naming(prefix=str(row["Prefix"]).strip(), pad=bool(row["Zero-pad"]),
                      width=nm.node_width(tree), leaf=str(row["Final group column"]).strip(),
                      prediction=str(row["Prediction column"]).strip(),
                      scored=str(row["Scored column"]).strip())
        planned = nm.planned_columns(tree, n, "scoring")
        problems += [f"{row['Tree']}: {e}" for e in nm.naming_errors(n, planned)]
        jobs.append((tree, n))
        plans[row["Tree"]] = planned
    for problem in problems:
        st.error(problem)
    for col, owners in nm.shared_between(plans).items():
        problems.append(col)
        st.error(f"Column **{col}** would be created by {' and '.join(owners)}, so one would "
                 "overwrite the other. Give these trees different prefixes or names.")
    if problems:
        return new_df

    clash = nm.clashes([c for cols in plans.values() for c in cols], list(new_df.columns))
    if clash:
        hint = nm.free_prefix(list(new_df.columns), {n.prefix for _, n in jobs})
        if not overwrite_warning(clash, hint, "overwrite_scored", "Your new data",
                                 "in the table above"):
            return new_df

    try:
        scored, summaries = exports.score_with_trees(jobs, new_df)
    except ValueError as exc:
        st.error(str(exc))
        return new_df
    for summary, (_, n) in zip(summaries, jobs):
        label = f"{summary['tree']}: " if len(jobs) > 1 else ""
        st.success(f"{label}Scored {summary['scored']:,} of {rows(summary['rows'])}.")
        if summary["not_scored"]:
            one = summary["not_scored"] == 1
            st.warning(f"{label}{rows(summary['not_scored'])} {'has' if one else 'have'} blank "
                       "or invalid values in columns the tree needs. "
                       f"{'It is' if one else 'They are'} kept in the file with "
                       f"{n.scored} = False and no prediction.")
        for col, count in summary["unseen_categories"].items():
            one = count == 1
            st.warning(f"{label}{rows(count)} {'has' if one else 'have'} a value in '{col}' "
                       "that did not appear in the training data, scored as if that column "
                       "matched none of the known values.")
    for tree, n in jobs:
        result = evaluation.holdout_scores(tree, scored, n)
        if not result:
            continue
        label = f"{tree.name}: " if len(jobs) > 1 else ""
        if not result["rows"]:
            st.info(f"{label}Your file has the target column '{result['target']}', but no "
                    "scored row has a value in it.")
            continue
        val = tree.scores()
        if tree.is_classifier:
            how = (f"accuracy **{result['Accuracy']:.3f}** (on its validation rows: "
                   f"{val.validation:.3f})")
        elif "R²" in result:
            how = (f"R² **{result['R²']:.3f}**, RMSE **{result['RMSE']:.2f}** (on its "
                   f"validation rows: R² {val.validation:.3f}, RMSE {val.extra_validation:.2f})")
        else:
            continue
        st.info(f"{label}Your file also has the target column '{result['target']}', so it "
                f"can be used as test data. On the {rows(result['rows'])} with a target value, "
                f"the tree's {how}. The target column is kept unchanged in the download.")
    st.dataframe(scored.head(20), hide_index=True)
    st.download_button("Download scored new data (CSV)",
                       scored.to_csv(index=False).encode("utf-8"),
                       file_name=file_name, mime="text/csv", type="primary",
                       on_click="ignore")
    return new_df


# ---------- page ----------

def main() -> None:
    #st.title("🌳 Jigyasa Tree Explorer")
    logo_col, title_col = st.columns([1, 8], vertical_alignment="center")
    if LOGO.exists():
        logo_col.image(str(LOGO), width=120)
    title_col.title("Jigyasa Tree Explorer")
    st.caption("Build, view, prune and refine decision trees.")
    if not library_ok():
        st.stop()

    st.session_state.setdefault("step", STEPS[0])
    # Streamlit forgets a widget's value when its step is not shown; keep these.
    for key in [k for k in st.session_state if str(k).startswith("keep__")]:
        st.session_state[key] = st.session_state[key]
    if LOGO.exists():
        st.logo(str(LOGO), size="large")
    with st.sidebar:
        st.radio("Steps", STEPS, key="step")
        session = st.session_state.get("session")
        if session is not None:
            p = session.prepared
            st.divider()
            st.caption(f"**Data:** {st.session_state.get('file_name', '')}")
            st.caption(f"**Predicting:** {p.target} ({p.model_type})")
            st.caption(f"**Edits so far:** {len(session.ops)}")
            if st.session_state.get("saved_trees"):
                st.caption(f"**Saved trees:** {len(st.session_state['saved_trees'])}")
        scroll_to_top_on_new_step()

    show_flash()
    {
        STEPS[0]: step_load,
        STEPS[1]: step_setup,
        STEPS[2]: step_original,
        STEPS[3]: step_prune,
        STEPS[4]: step_results,
    }[st.session_state["step"]]()

main()
