"""Check the app's results against the jigyasa_tree library itself.

The check builds the same tree a second time with the library alone: it
trains a new model with the same data and settings, then repeats the user's
edits (prune, suggest_splits + create_subtree) with the library's own
functions. It then compares the files the app produces (rules, labelled data,
scored data) and the scores the app shows with what the library gives.

It also writes a "library check kit": a zip with the training data, the app's
files and a short Python script that repeats the check with nothing but
pandas and jigyasa_tree, for anyone who wants to run it themselves.
"""
from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, mean_squared_error,
                             precision_recall_fscore_support, r2_score)

from jigyasa_tree import JigyasaTreeClassifier, JigyasaTreeRegressor

from . import evaluation, exports
from .data_prep import features_for_new_data
from .naming import LIBRARY_NODE, Naming, node_width


@dataclass
class Check:
    what: str
    passed: bool
    detail: str


def replay(session):
    """Build the session's tree again with the library alone."""
    p = session.prepared
    cls = JigyasaTreeClassifier if p.model_type == "classifier" else JigyasaTreeRegressor
    tree = cls(target_name=p.target, **session.params)
    tree.fit(p.train_data, p.val_data, p.X_train, p.y_train, p.X_val, p.y_val)
    for op in session.ops:
        if op[0] == "prune":
            tree.prune(node_id=op[1])
        else:
            node, feature, variables = op[1], op[2], op[3]
            settings = op[4] if len(op) > 4 else {}
            tree.suggest_splits(var_list=list(variables), node_id=node, **settings)
            tree.create_subtree(node_id=node, var_to_add=feature)
    return tree


def _same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind in "fc" or b.dtype.kind in "fc":
        return bool(np.allclose(a.astype(float), b.astype(float), rtol=1e-9, atol=1e-12,
                                equal_nan=True))
    return bool((a == b).all())


def _flags(frame: pd.DataFrame, columns) -> np.ndarray:
    return frame[list(columns)].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int).values


def _mismatch(app: np.ndarray, lib: np.ndarray) -> str:
    if app.shape != lib.shape:
        return f"different sizes: app {app.shape}, library {lib.shape}"
    return f"{int((app != lib).sum())} values differ"


def _reachable_leaves(t) -> int:
    """Final groups reachable from the top. Pruning leaves unused nodes behind."""
    count, stack = 0, [0]
    while stack:
        node = stack.pop()
        if t.children_left[node] == -1:
            count += 1
        else:
            stack += [t.children_left[node], t.children_right[node]]
    return count


def _metric(session, y, pred) -> dict:
    if session.is_classifier:
        return {"Accuracy": accuracy_score(y, pred)}
    return {"R²": r2_score(y, pred), "RMSE": float(np.sqrt(mean_squared_error(y, pred)))}


def check_session(session, naming: Naming | None = None,
                  new_df: pd.DataFrame | None = None) -> list[Check]:
    """Compare the app's results for one tree with the library's."""
    naming = naming or Naming(width=node_width(session))
    p = session.prepared
    lib = replay(session)
    checks: list[Check] = []

    # 1. The tree itself: same splits, thresholds, row counts and values.
    a, b = session.tree.model.tree_, lib.model.tree_
    parts = ["children_left", "children_right", "feature", "threshold", "n_node_samples",
             "value", "impurity"]
    bad = [name for name in parts if not _same(getattr(a, name), getattr(b, name))]
    checks.append(Check("Tree structure (splits, thresholds, node sizes, values)", not bad,
                        f"{a.node_count} nodes, all equal" if not bad
                        else "Differences in: " + ", ".join(bad)))

    # 2. Python rules file = the library's get_rules(), with the chosen names.
    app_rules = [line for line in exports.python_rules(session, naming).splitlines()
                 if line and not line.startswith("#")]
    lib_rules = [naming.rename_rule(rule) for rule in lib.get_rules()]
    checks.append(Check("Decision rules (Python file) vs library get_rules()",
                        app_rules == lib_rules,
                        f"{len(lib_rules)} rules, identical" if app_rules == lib_rules
                        else f"app has {len(app_rules)} rules, library {len(lib_rules)}; "
                             "the text differs"))

    # 3. Readable rules: one rule per final group of the library's tree.
    leaves = _reachable_leaves(lib.model.tree_)
    readable = exports.readable_rules(session, naming).count("\nRule for node ")
    checks.append(Check("Readable rules: one rule per final group", readable == leaves,
                        f"{readable} rules, library tree has {leaves} final groups"))

    # 4-6. Labelled data file vs the library's node data and predictions.
    labelled = pd.read_csv(io.BytesIO(exports.labelled_data(session, naming)))
    lib_train, lib_val = lib.get_node_data()
    for part, lib_nodes, X in (("train", lib_train, p.X_train),
                               ("validation", lib_val, p.X_val)):
        app_part = labelled[labelled[naming.dataset].astype(str) == part]
        node_cols = [c for c in lib_nodes.columns if LIBRARY_NODE.match(str(c))]
        mapping = naming.rename_map(node_cols)
        missing = [mapping[c] for c in node_cols if mapping[c] not in app_part.columns]
        if missing:
            checks.append(Check(f"Node columns, {part} rows", False,
                                "Missing in the app's file: " + ", ".join(missing)))
        else:
            app_flags = _flags(app_part, [mapping[c] for c in node_cols])
            lib_flags = _flags(lib_nodes, node_cols)
            ok = _same(app_flags, lib_flags)
            checks.append(Check(f"Node columns, {part} rows vs library get_node_data()", ok,
                                f"{len(node_cols)} columns × {len(app_part)} rows, all equal"
                                if ok else _mismatch(app_flags, lib_flags)))
        lib_pred = lib.model.predict(X[lib.feature_names])
        lib_leaf = lib.model.apply(X[lib.feature_names])
        app_pred = app_part[naming.prediction].to_numpy()
        if not session.is_classifier:
            app_pred = app_pred.astype(float)
        else:
            app_pred = app_pred.astype(str)
            lib_pred = lib_pred.astype(str)
        ok_pred = _same(app_pred, lib_pred)
        ok_leaf = _same(app_part[naming.leaf].to_numpy(), lib_leaf)
        checks.append(Check(f"Predictions and final group, {part} rows vs library model",
                            ok_pred and ok_leaf,
                            f"{len(app_part)} rows, all equal" if ok_pred and ok_leaf else
                            f"predictions {'equal' if ok_pred else 'differ'}, final groups "
                            f"{'equal' if ok_leaf else 'differ'}"))

    # 7. Row counts shown in the node table vs the library's node data.
    table = session.node_table()
    counts_ok = all(int(row["Rows (train)"]) == int((lib_train[f"NO{row['Node']}"] == 1).sum())
                    and int(row["Rows (validation)"])
                    == int((lib_val[f"NO{row['Node']}"] == 1).sum())
                    for _, row in table.iterrows())
    checks.append(Check("Row counts in the node table vs library node data", counts_ok,
                        f"{len(table)} nodes, all equal" if counts_ok else "Some counts differ"))

    # 8. Scores shown on screen vs scores worked out from the library's predictions.
    shown = session.scores()
    lib_scores = {
        "train": _metric(session, p.y_train, lib.model.predict(p.X_train[lib.feature_names])),
        "validation": _metric(session, p.y_val, lib.model.predict(p.X_val[lib.feature_names])),
    }
    app_scores = {"train": {shown.name: shown.train}, "validation": {shown.name:
                                                                     shown.validation}}
    if shown.extra_name:
        app_scores["train"][shown.extra_name] = shown.extra_train
        app_scores["validation"][shown.extra_name] = shown.extra_validation
    ok = all(abs(app_scores[s][m] - lib_scores[s][m]) < 1e-12
             for s in lib_scores for m in lib_scores[s])
    detail = "; ".join(f"{m} {s} {lib_scores[s][m]:.4f}" for s in lib_scores
                       for m in lib_scores[s])
    checks.append(Check("Scores on screen vs library predictions", ok, detail))

    # 9. Leaf summary (rows, rates or means, lift) vs the library's node data.
    checks.append(_check_leaf_summary(session, lib, lib_train, lib_val))

    # 10. Confusion matrix and per-class scores vs the library model's predictions.
    if session.is_classifier:
        checks.append(_check_confusion(session, lib))

    # 11. Scored new data vs the library's get_tree_rules_and_add_node_variables().
    if new_df is not None:
        checks.extend(_check_scoring(session, naming, lib, new_df))
    return checks


def _check_leaf_summary(session, lib, lib_train, lib_val) -> Check:
    target = session.prepared.target
    app = evaluation.leaf_summary(session, all_classes=True).set_index("Node")
    t = lib.model.tree_
    leaves, stack = [], [0]
    while stack:
        node = stack.pop()
        if t.children_left[node] == -1:
            leaves.append(int(node))
        else:
            stack += [t.children_left[node], t.children_right[node]]
    if sorted(leaves) != sorted(app.index):
        return Check("Leaf summary vs library node data", False,
                     f"final groups differ: app {sorted(app.index)}, library {sorted(leaves)}")
    bad = 0
    for part, data in (("train", lib_train), ("validation", lib_val)):
        for node in leaves:
            inside = data.loc[data[f"NO{node}"] == 1, target]
            row = app.loc[node]
            expected = {f"Rows ({part})": len(inside),
                        f"Share of rows ({part})": len(inside) / len(data)}
            if session.is_classifier:
                for c in evaluation.classes(session):
                    rate = (inside == c).mean() if len(inside) else np.nan
                    base = (data[target] == c).mean()
                    expected[f"{c} rate ({part})"] = rate
                    expected[f"{c} lift ({part})"] = rate / base if base else np.nan
            else:
                mean = inside.mean() if len(inside) else np.nan
                expected[f"Mean {target} ({part})"] = mean
                expected[f"Lift ({part})"] = mean / data[target].mean()
            bad += sum(not _same([row[col]], [value]) for col, value in expected.items())
    return Check("Leaf summary (rows, rates or means, lift) vs library node data", not bad,
                 f"{len(leaves)} final groups, all values equal" if not bad
                 else f"{bad} values differ")


def _check_confusion(session, lib) -> Check:
    p = session.prepared
    labels = evaluation.classes(session)
    bad = []
    for part, X, y in (("train", p.X_train, p.y_train), ("validation", p.X_val, p.y_val)):
        lib_pred = lib.model.predict(X[lib.feature_names])
        if not _same(evaluation.confusion(session, part).values,
                     confusion_matrix(y, lib_pred, labels=labels)):
            bad.append(f"confusion matrix ({part})")
        precision, recall, f1, support = precision_recall_fscore_support(
            y, lib_pred, labels=labels, zero_division=0)
        app = evaluation.class_scores(session, part).iloc[:len(labels)]
        if not (_same(app["Precision"], precision) and _same(app["Recall"], recall)
                and _same(app["F1"], f1) and _same(app["Rows"], support)):
            bad.append(f"per-class scores ({part})")
    return Check("Confusion matrix and per-class scores vs library predictions", not bad,
                 f"{len(labels)} classes, train and validation, all equal" if not bad
                 else "Differences in: " + ", ".join(bad))


def _check_scoring(session, naming, lib, new_df) -> list[Check]:
    scored, _ = exports.score_new_data(session, new_df, naming)
    prepared = features_for_new_data(new_df, session.prepared.spec)
    features = prepared.features[prepared.complete]
    app_rows = scored[scored[naming.scored].astype(bool)]
    if not len(features):
        return [Check("Scored new data", True, "No complete rows to compare")]
    lib_nodes, _ = lib.get_tree_rules_and_add_node_variables(features)
    node_cols = [c for c in lib_nodes.columns if LIBRARY_NODE.match(str(c))]
    mapping = naming.rename_map(node_cols)
    app_flags = _flags(app_rows, [mapping[c] for c in node_cols])
    lib_flags = _flags(lib_nodes, node_cols)
    ok_flags = _same(app_flags, lib_flags)
    lib_pred = lib.model.predict(features[lib.feature_names])
    app_pred = app_rows[naming.prediction].to_numpy()
    if session.is_classifier:
        ok_pred = _same(app_pred.astype(str), lib_pred.astype(str))
    else:
        ok_pred = _same(app_pred.astype(float), lib_pred)
    ok_leaf = _same(app_rows[naming.leaf].astype(int).to_numpy(),
                    lib.model.apply(features[lib.feature_names]))
    return [
        Check("Scored data: node columns vs library get_tree_rules_and_add_node_variables()",
              ok_flags, f"{len(node_cols)} columns × {len(app_rows)} rows, all equal"
              if ok_flags else _mismatch(app_flags, lib_flags)),
        Check("Scored data: predictions and final group vs library model", ok_pred and ok_leaf,
              f"{len(app_rows)} rows, all equal" if ok_pred and ok_leaf else
              f"predictions {'equal' if ok_pred else 'differ'}, final groups "
              f"{'equal' if ok_leaf else 'differ'}"),
    ]


def report_text(session, checks: list[Check]) -> str:
    lines = [
        "jigyasa_tree app: check against the library",
        f"Tree: {session.name}",
        f"Target: {session.prepared.target} ({session.prepared.model_type})",
        f"Settings: {json.dumps(session.params, default=str)}",
        "Edits repeated with the library: "
        + (", ".join(_describe(op) for op in session.ops) or "none"),
        "",
    ]
    for check in checks:
        lines.append(f"[{'PASS' if check.passed else 'FAIL'}] {check.what}")
        lines.append(f"       {check.detail}")
    passed = sum(c.passed for c in checks)
    lines += ["", f"{passed} of {len(checks)} checks passed."]
    return "\n".join(lines) + "\n"


def _describe(op) -> str:
    if op[0] == "prune":
        return f"prune node {op[1]}"
    settings = op[4] if len(op) > 4 else {}
    extra = f" (suggestion settings: {settings})" if settings else ""
    return f"rebuild node {op[1]} with '{op[2]}'{extra}"


# ---------- the kit for checking outside the app ----------

_SCRIPT = '''"""Check the jigyasa_tree app's files against the jigyasa_tree library.

Needs only pandas, numpy and jigyasa_tree. Run it in this folder:

    python check_with_library.py

It trains the tree again with the library, repeats the edits made in the app,
and compares the result with the files the app produced.
"""
import numpy as np
import pandas as pd

from jigyasa_tree import {cls}

TARGET = {target!r}
FEATURES = {features!r}
SETTINGS = {params!r}
EDITS = {ops!r}
PREFIX, PAD, WIDTH = {prefix!r}, {pad!r}, {width!r}
LEAF, PREDICTION, DATASET, SCORED = {leaf!r}, {prediction!r}, {dataset!r}, {scored!r}


def name(node_column):
    number = int(node_column[2:])
    return f"{{PREFIX}}{{number:0{{WIDTH}}d}}" if PAD else f"{{PREFIX}}{{number}}"


def flags(frame, columns):
    return frame[columns].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int).values


train = pd.read_csv("train_data.csv")
val = pd.read_csv("validation_data.csv")
tree = {cls}(target_name=TARGET, **SETTINGS)
tree.fit(train, val, train[FEATURES], train[TARGET], val[FEATURES], val[TARGET])
for edit in EDITS:
    if edit[0] == "prune":
        tree.prune(node_id=edit[1])
    else:
        tree.suggest_splits(var_list=edit[3], node_id=edit[1], **(edit[4] if len(edit) > 4 else {{}}))
        tree.create_subtree(node_id=edit[1], var_to_add=edit[2])

results = []


def check(what, ok):
    results.append(ok)
    print(("PASS  " if ok else "FAIL  ") + what)


rules = [line for line in open("decision_rules.py").read().splitlines()
         if line and not line.startswith("#")]
library_rules = []
for rule in tree.get_rules():
    for column in sorted(set(__import__("re").findall(r"'(NO\\d+)'", rule))):
        rule = rule.replace(repr(column), repr(name(column)))
    library_rules.append(rule)
check("Python rules match tree.get_rules()", rules == library_rules)

app = pd.read_csv("labelled_data.csv")
node_train, node_val = tree.get_node_data()
for part, nodes, data in (("train", node_train, train), ("validation", node_val, val)):
    rows = app[app[DATASET].astype(str) == part]
    columns = [c for c in nodes.columns if c.startswith("NO") and c[2:].isdigit()]
    check(f"Node columns match tree.get_node_data(), {{part}} rows",
          flags(rows, [name(c) for c in columns]).tolist() == flags(nodes, columns).tolist())
    prediction = tree.model.predict(data[FEATURES])
    same = (rows[PREDICTION].astype(str).tolist() == prediction.astype(str).tolist()
            if {is_classifier!r} else
            np.allclose(rows[PREDICTION].astype(float), prediction.astype(float)))
    check(f"Predictions match the library model, {{part}} rows", bool(same))
    check(f"Final groups match the library model, {{part}} rows",
          rows[LEAF].tolist() == tree.model.apply(data[FEATURES]).tolist())

try:
    new = pd.read_csv("new_data_prepared.csv")
    scored = pd.read_csv("scored_data.csv")
except FileNotFoundError:
    new = None
if new is not None:
    done = scored[scored[SCORED].astype(str).str.lower() == "true"].reset_index(drop=True)
    nodes, _ = tree.get_tree_rules_and_add_node_variables(new)
    columns = [c for c in nodes.columns if c.startswith("NO") and c[2:].isdigit()]
    check("Scored data node columns match get_tree_rules_and_add_node_variables()",
          flags(done, [name(c) for c in columns]).tolist() == flags(nodes, columns).tolist())
    prediction = tree.model.predict(new[FEATURES])
    same = (done[PREDICTION].astype(str).tolist() == prediction.astype(str).tolist()
            if {is_classifier!r} else
            np.allclose(done[PREDICTION].astype(float), prediction.astype(float)))
    check("Scored data predictions match the library model", bool(same))

print(f"\\n{{sum(results)}} of {{len(results)}} checks passed.")
'''


def check_kit(session, naming: Naming | None = None, new_df: pd.DataFrame | None = None) -> bytes:
    """A zip for repeating the check outside the app with pandas and jigyasa_tree only.

    It contains the (confidential) training data, so treat it like the data.
    """
    naming = naming or Naming(width=node_width(session))
    p = session.prepared
    script = _SCRIPT.format(
        cls="JigyasaTreeClassifier" if session.is_classifier else "JigyasaTreeRegressor",
        target=p.target, features=list(p.spec.feature_names), params=session.params,
        ops=[list(op) for op in session.ops], prefix=naming.prefix, pad=naming.pad,
        width=naming.width, leaf=naming.leaf, prediction=naming.prediction,
        dataset=naming.dataset, scored=naming.scored, is_classifier=session.is_classifier)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as kit:
        kit.writestr("check_with_library.py", script)
        kit.writestr("train_data.csv", p.train_data.to_csv(index=False))
        kit.writestr("validation_data.csv", p.val_data.to_csv(index=False))
        kit.writestr("decision_rules.py", exports.python_rules(session, naming))
        kit.writestr("labelled_data.csv", exports.labelled_data(session, naming))
        if new_df is not None:
            prepared = features_for_new_data(new_df, p.spec)
            features = prepared.features[prepared.complete]
            kit.writestr("new_data_prepared.csv", features.to_csv(index=False))
            scored, _ = exports.score_new_data(session, new_df, naming)
            kit.writestr("scored_data.csv", scored.to_csv(index=False))
        kit.writestr("README.txt", (
            "Library check kit from the jigyasa_tree app\n\n"
            f"Tree: {session.name}\n\n"
            "1. pip install jigyasa_tree (0.1.4 or newer) and pandas.\n"
            "2. Unzip this folder and run:  python check_with_library.py\n\n"
            "The script trains the tree again with the jigyasa_tree library, repeats the\n"
            "edits made in the app, and compares the library's results with the app's\n"
            "files in this folder. Every line should say PASS.\n\n"
            "This folder contains your data. Keep it as confidential as the data itself.\n"))
    return buffer.getvalue()
