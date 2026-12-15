"""Ways to judge a tree beyond one score: per-class scores and a confusion
matrix for classifiers, a summary of the final groups with lift, and a
side-by-side comparison of several trees."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)

PARTS = ("train", "validation")


def _part(session, part: str):
    p = session.prepared
    return (p.X_train, p.y_train) if part == "train" else (p.X_val, p.y_val)


def classes(session) -> list:
    """The classes in the order the model knows them."""
    return list(session.tree.model.classes_)


# ---------- classifiers ----------

def confusion(session, part: str = "validation") -> pd.DataFrame:
    """Rows: actual class. Columns: predicted class. Cells: number of rows."""
    X, y = _part(session, part)
    labels = classes(session)
    matrix = confusion_matrix(y, session.predict(X), labels=labels)
    table = pd.DataFrame(matrix, index=[str(c) for c in labels],
                         columns=[str(c) for c in labels])
    table.index.name = "Actual ↓ · Predicted →"
    return table


def class_scores(session, part: str = "validation") -> pd.DataFrame:
    """Precision, recall and F1 for each class, plus the averages."""
    X, y = _part(session, part)
    labels = classes(session)
    pred = session.predict(X)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=labels, zero_division=0)
    table = pd.DataFrame({"Class": [str(c) for c in labels], "Precision": precision,
                          "Recall": recall, "F1": f1, "Rows": support.astype(int)})
    weights = support / support.sum() if support.sum() else np.zeros(len(labels))
    averages = pd.DataFrame({
        "Class": ["Average (each class counts equally)", "Average (weighted by rows)"],
        "Precision": [precision.mean(), (precision * weights).sum()],
        "Recall": [recall.mean(), (recall * weights).sum()],
        "F1": [f1.mean(), (f1 * weights).sum()],
        "Rows": [int(support.sum())] * 2,
    })
    return pd.concat([table, averages], ignore_index=True)


def balanced_accuracy(session, part: str = "validation") -> float:
    X, y = _part(session, part)
    return float(balanced_accuracy_score(y, session.predict(X)))


def default_focus(session):
    """The class a leaf summary looks at first: the least common one in training."""
    counts = session.prepared.y_train.value_counts()
    known = [c for c in classes(session) if c in counts.index]
    return min(known, key=lambda c: (counts[c], classes(session).index(c)))


# ---------- leaf summary with lift ----------

def _leaves(session) -> list[tuple[int, str]]:
    """(node, path) for every final group of the current tree."""
    table = session.node_table()
    leaves = table[table["Type"] != "Split"]
    return [(int(r["Node"]), r["Path from the top"]) for _, r in leaves.iterrows()]


def _members(session, node: int, part: str) -> pd.Series:
    data = session.tree.node_train if part == "train" else session.tree.node_val
    return data[f"NO{node}"] == 1


def leaf_summary(session, focus=None, all_classes: bool = False) -> pd.DataFrame:
    """One row per final group: size, rate (or mean) of the target, and lift.

    Lift = the group's rate (or mean) / the rate (or mean) in all rows. A lift
    of 2 means the group has twice the overall rate. Groups are sorted by lift
    on the training rows, highest first, with running totals so the top groups
    can be read as "the best x% of rows hold y% of the class".

    Classifiers: `focus` is the class to look at (default: the least common).
    With all_classes=True the rate and lift of every class are included
    (for the downloaded file).
    """
    target = session.prepared.target
    train, val = session.tree.node_train, session.tree.node_val
    leaves = _leaves(session)
    rows = []
    if session.is_classifier:
        focus = default_focus(session) if focus is None else focus
        wanted = classes(session) if all_classes else [focus]
        overall = {part: {c: float((data[target] == c).mean()) for c in wanted}
                   for part, data in (("train", train), ("validation", val))}
    else:
        overall = {"train": float(train[target].mean()),
                   "validation": float(val[target].mean())}

    for node, path in leaves:
        row = {"Node": node, "Rule": path}
        for part, data in (("train", train), ("validation", val)):
            inside = data.loc[_members(session, node, part), target]
            row[f"Rows ({part})"] = int(len(inside))
            row[f"Share of rows ({part})"] = len(inside) / len(data) if len(data) else np.nan
            if session.is_classifier:
                for c in wanted:
                    rate = float((inside == c).mean()) if len(inside) else np.nan
                    base = overall[part][c]
                    row[f"{c} rate ({part})"] = rate
                    row[f"{c} lift ({part})"] = rate / base if base else np.nan
                    row[f"_{c} count ({part})"] = int((inside == c).sum())
            else:
                mean = float(inside.mean()) if len(inside) else np.nan
                base = overall[part]
                row[f"Mean {target} ({part})"] = mean
                row[f"Lift ({part})"] = mean / base if base else np.nan
        rows.append(row)

    table = pd.DataFrame(rows)
    sort_col = f"{focus} lift (train)" if session.is_classifier else "Lift (train)"
    table = table.sort_values([sort_col, "Rows (train)"], ascending=[False, False],
                              na_position="last").reset_index(drop=True)
    table.insert(0, "Rank", range(1, len(table) + 1))
    table["Cumulative share of rows (train)"] = table["Share of rows (train)"].cumsum()
    if session.is_classifier:
        total = (train[target] == focus).sum()
        captured = table[f"_{focus} count (train)"].cumsum()
        table[f"Cumulative share of all {focus} (train)"] = captured / total if total else np.nan
    return table[[c for c in table.columns if not c.startswith("_")]]


def overall_line(session, focus=None) -> str:
    """The overall rate or mean the lift is measured against, in words."""
    target = session.prepared.target
    train, val = session.prepared.y_train, session.prepared.y_val
    if session.is_classifier:
        focus = default_focus(session) if focus is None else focus
        return (f"Overall, {(train == focus).mean():.1%} of training rows and "
                f"{(val == focus).mean():.1%} of validation rows are {focus}.")
    return (f"Overall mean {target}: {train.mean():.4g} (training), {val.mean():.4g} "
            "(validation).")


# ---------- comparing trees ----------

def depth(session) -> int:
    return max(d for _, d, _ in session._walk())


def compare_trees(trees: dict) -> pd.DataFrame:
    """One row per tree: what it predicts, its size, its edits and its scores."""
    rows = []
    for name, session in trees.items():
        p = session.prepared
        scores = session.scores()
        row = {
            "Tree": name,
            "Data": getattr(session, "data_name", ""),
            "Predicts": f"{p.target} ({p.model_type})",
            "Final groups": session.leaf_count(),
            "Depth": depth(session),
            "Edits": len(session.ops),
            "Training rows": len(p.train_data),
            "Validation rows": len(p.val_data),
        }
        if session.is_classifier:
            row["Accuracy (training)"] = scores.train
            row["Accuracy (validation)"] = scores.validation
            row["Balanced accuracy (validation)"] = balanced_accuracy(session)
        else:
            row["R² (training)"] = scores.train
            row["R² (validation)"] = scores.validation
            row["RMSE (training)"] = scores.extra_train
            row["RMSE (validation)"] = scores.extra_validation
        rows.append(row)
    table = pd.DataFrame(rows)
    # Scores first, so they are visible without scrolling; the data details last.
    details = ["Data", "Training rows", "Validation rows"]
    return table[[c for c in table.columns if c not in details] + details]


def best_tree(table: pd.DataFrame) -> str | None:
    """The tree with the best validation score, if all trees can be compared.

    Trees are comparable only when they predict the same target from the
    same data split.
    """
    if len(table) < 2:
        return None
    same = table[["Data", "Predicts", "Training rows", "Validation rows"]].nunique().max() == 1
    if not same:
        return None
    col = ("Accuracy (validation)" if "Accuracy (validation)" in table.columns
           else "R² (validation)")
    # Ties go to the simpler tree (fewer final groups).
    ranked = table.assign(_score=-table[col]).sort_values(["_score", "Final groups"],
                                                          kind="stable")
    return str(ranked.iloc[0]["Tree"])


# ---------- new data that already has the target (a test or holdout file) ----------

def holdout_scores(session, scored: pd.DataFrame, naming) -> dict | None:
    """How well the tree predicts a scored file that also has the target column.

    Returns None when the file has no target column. Only rows the tree scored
    and that have a target value count. The target column itself is never
    changed by scoring.
    """
    target = session.prepared.target
    if target not in scored.columns or target in (naming.prediction, naming.leaf, naming.scored):
        return None
    done = scored[scored[naming.scored].astype(bool) & scored[target].notna()]
    result = {"target": target, "rows": int(len(done))}
    if not len(done):
        return result
    if session.is_classifier:
        result["Accuracy"] = float((done[target].astype(str)
                                    == done[naming.prediction].astype(str)).mean())
    else:
        actual = pd.to_numeric(done[target], errors="coerce")
        predicted = pd.to_numeric(done[naming.prediction], errors="coerce")
        ok = actual.notna() & predicted.notna()
        result["rows"] = int(ok.sum())
        if ok.sum() >= 2:
            a, p = actual[ok].to_numpy(float), predicted[ok].to_numpy(float)
            total = ((a - a.mean()) ** 2).sum()
            result["R²"] = float(1 - ((a - p) ** 2).sum() / total) if total else float("nan")
            result["RMSE"] = float(np.sqrt(((a - p) ** 2).mean()))
    return result
