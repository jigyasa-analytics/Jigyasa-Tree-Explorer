"""Wraps a jigyasa_tree model for the app: train, view, prune, refine, undo.

All tree logic comes from the jigyasa_tree library. This module adds what an
interactive app needs on top: undo and reset, a readable table of nodes,
scores after every change, and the tree picture as an image.
"""
from __future__ import annotations

import copy
import hashlib
import io
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score

from jigyasa_tree import JigyasaTreeClassifier, JigyasaTreeRegressor

from .data_prep import PreparedData, dummy_name

# The library state that changes when the tree is edited. Snapshots of these
# make undo and reset possible.
_STATE = ("model", "node_train", "node_val", "rules_train", "rules_val",
          "suggestions", "suggestions_node")


# Target size of the text inside the tree picture, in screen pixels.
TEXT_PIXELS = 13.0
_NODE_ID = re.compile(r"Node ID\s*:\s*(\d+)")


@dataclass
class TreePicture:
    """The tree image and each node's box in it, in pixels from the top left."""

    png: bytes
    width: int
    height: int
    boxes: dict


def _fmt(value: float) -> str:
    return f"{value:.4g}"


@dataclass
class Scores:
    name: str
    train: float
    validation: float
    extra_name: str | None = None
    extra_train: float | None = None
    extra_validation: float | None = None


class TreeSession:
    """One trained tree plus the user's edits."""

    MAX_UNDO = 30

    def __init__(self, prepared: PreparedData, params: dict):
        self.prepared = prepared
        self.params = dict(params)
        cls = JigyasaTreeClassifier if prepared.model_type == "classifier" else JigyasaTreeRegressor
        self.tree = cls(target_name=prepared.target, **self.params)
        self.tree.fit(prepared.train_data, prepared.val_data, prepared.X_train,
                      prepared.y_train, prepared.X_val, prepared.y_val)
        self._original = self._snapshot()
        self.original_scores = self.scores()
        # Converted text columns ("region = North") read better as words.
        self._categories = {
            dummy_name(col, cat): (col, cat)
            for col, cats in prepared.spec.text_categories.items() for cat in cats
        }
        self._undo: list[tuple[str, dict]] = []
        self.log: list[str] = ["Trained the tree."]
        self.version = 0
        # The edits that lead from the trained tree to the current one, so the
        # result can be rebuilt with the library alone and compared.
        self.ops: list[tuple] = []
        self.name = "Current tree"

    # ---------- state, undo and reset ----------

    def _snapshot(self) -> dict:
        state = {name: getattr(self.tree, name) for name in _STATE}
        state["ops"] = list(getattr(self, "ops", []))
        # The library edits the model in place when building a subtree, so it
        # is copied. The data frames are replaced, never edited, on each change.
        state["model"] = copy.deepcopy(self.tree.model)
        return state

    def _restore(self, state: dict) -> None:
        for name in _STATE:
            setattr(self.tree, name, state[name])
        self.tree.model = copy.deepcopy(state["model"])
        self.ops = list(state["ops"])

    def _changed(self, label: str, before: dict) -> None:
        self._undo.append((label, before))
        del self._undo[:-self.MAX_UNDO]
        self.log.append(label)
        self.version += 1

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def last_change(self) -> str | None:
        return self._undo[-1][0] if self._undo else None

    def undo(self) -> str:
        if not self._undo:
            raise ValueError("There is nothing to undo.")
        label, state = self._undo.pop()
        self._restore(state)
        self.log.append(f"Undid: {label}")
        self.version += 1
        return label

    def reset(self) -> None:
        before = self._snapshot()
        self._restore(self._original)
        self._changed("Reset to the original trained tree.", before)

    # ---------- edits ----------

    def prune(self, node_id: int) -> None:
        before = self._snapshot()
        self.tree.prune(node_id=node_id)
        self.ops.append(("prune", int(node_id)))
        self._changed(f"Pruned node {node_id}.", before)

    def suggest(self, node_id: int, variables: list[str], criterion: str | None = None,
                min_leaf_share: float | None = None) -> pd.DataFrame:
        """The library's best splits for a pruned node.

        criterion: the split quality measure for the suggestions (default: the
        tree's own, as the library does). min_leaf_share: the smallest share of
        the node's rows on each side of a split (default: the library's 5%).
        """
        if not variables:
            raise ValueError("Choose at least one variable to try.")
        settings = {}
        if criterion and criterion != self.params.get("criterion"):
            settings["criterion"] = criterion
        if min_leaf_share is not None and abs(min_leaf_share - 0.05) > 1e-12:
            settings["min_samples_leaf"] = float(min_leaf_share)
        _, suggestions = self.tree.suggest_splits(var_list=list(variables), node_id=node_id,
                                                  **settings)
        self._suggested_with = (int(node_id), list(variables), settings)
        return suggestions

    def rebuild(self, node_id: int, feature: str) -> None:
        before = self._snapshot()
        used = getattr(self, "_suggested_with", None)
        mine = used and used[0] == int(node_id)
        variables = used[1] if mine else [feature]
        settings = dict(used[2]) if mine and len(used) > 2 else {}
        self.tree.create_subtree(node_id=node_id, var_to_add=feature)
        self.ops.append(("rebuild", int(node_id), feature, variables, settings))
        self._changed(f"Rebuilt node {node_id} with a split on '{feature}'.", before)

    def original_view(self) -> "TreeSession":
        """The tree as it was trained, before any edit (built once, then reused)."""
        view = getattr(self, "_original_view", None)
        if view is None or view._original is not self._original:
            view = self.frozen_copy("Original tree")
            view._restore(self._original)
            view._original_view = view
            self._original_view = view
        return view

    def frozen_copy(self, name: str) -> "TreeSession":
        """An independent copy of the tree as it is now, for keeping and scoring.

        Later edits to this session do not change the copy, and vice versa.
        """
        twin = copy.copy(self)
        twin.tree = copy.copy(self.tree)
        twin.tree.model = copy.deepcopy(self.tree.model)
        twin.tree.plot_result = None
        twin.ops = list(self.ops)
        twin.log = list(self.log)
        twin._undo = []
        twin.name = name
        return twin

    # ---------- reading the tree ----------

    @property
    def is_classifier(self) -> bool:
        return self.prepared.model_type == "classifier"

    def _walk(self):
        """Yield (node, depth, conditions) for every node still in the tree."""
        t = self.tree.model.tree_
        names = self.tree.feature_names
        stack = [(0, 0, [])]
        while stack:
            node, depth, conditions = stack.pop()
            yield node, depth, conditions
            left, right = t.children_left[node], t.children_right[node]
            if left != -1:
                low, high = self._condition(names[t.feature[node]], t.threshold[node])
                stack.append((right, depth + 1, conditions + [high]))
                stack.append((left, depth + 1, conditions + [low]))

    def _condition(self, name: str, threshold: float) -> tuple[str, str]:
        """Words for the left (<=) and right (>) branch of a split."""
        if name in self._categories and 0 <= threshold < 1:
            col, cat = self._categories[name]
            return f"{col} is not {cat}", f"{col} is {cat}"
        return f"{name} <= {_fmt(threshold)}", f"{name} > {_fmt(threshold)}"

    def _was_split(self, node: int) -> bool:
        return self.tree.org_model.tree_.children_left[node] != -1

    def _is_leaf(self, node: int) -> bool:
        return self.tree.model.tree_.children_left[node] == -1

    def prunable_nodes(self) -> list[int]:
        """Nodes that currently split, so they can be pruned.

        Deepest first, so the default choice prunes a small branch rather than
        the whole tree (node 0) by accident.
        """
        splits = [(d, int(n)) for n, d, _ in self._walk() if not self._is_leaf(n)]
        return [n for _, n in sorted(splits, key=lambda item: (-item[0], item[1]))]

    def rebuildable_nodes(self) -> list[int]:
        """Nodes that split in the original tree and are pruned now."""
        return sorted(int(n) for n, _, _ in self._walk()
                      if self._is_leaf(n) and self._was_split(n))

    def _summary(self, rows: pd.Series) -> str:
        if rows.empty:
            return "no rows"
        if self.is_classifier:
            counts = rows.value_counts()
            return f"{counts.index[0]} ({counts.iloc[0] / len(rows):.0%})"
        return f"mean {_fmt(rows.mean())}"

    def node_table(self) -> pd.DataFrame:
        t = self.tree.model.tree_
        names = self.tree.feature_names
        target = self.prepared.target
        train, val = self.tree.node_train, self.tree.node_val
        result_label = "Most common class (share)" if self.is_classifier else "Mean target"
        rows = []
        for node, depth, conditions in sorted(self._walk(), key=lambda item: item[0]):
            if not self._is_leaf(node):
                kind = "Split"
                split = self._condition(names[t.feature[node]], t.threshold[node])[0]
            elif self._was_split(node):
                kind = "Pruned (can be rebuilt)"
                split = ""
            else:
                kind = "Leaf"
                split = ""
            in_train = train[f"NO{node}"] == 1
            in_val = val[f"NO{node}"] == 1
            rows.append({
                "Node": int(node),
                "Level": depth,
                "Type": kind,
                "Splits on": split,
                "Rows (train)": int(in_train.sum()),
                "Rows (validation)": int(in_val.sum()),
                result_label: self._summary(train.loc[in_train, target]),
                "Path from the top": " AND ".join(conditions) if conditions else "All rows",
            })
        return pd.DataFrame(rows)

    def node_label(self, node: int) -> str:
        table = self.node_table().set_index("Node")
        row = table.loc[node]
        detail = row["Splits on"] or row["Type"].lower()
        return f"Node {node}: {detail} ({row['Rows (train)']} training rows)"

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.tree.model.predict(X[self.tree.feature_names])

    def leaf_of(self, X: pd.DataFrame) -> np.ndarray:
        return self.tree.model.apply(X[self.tree.feature_names])

    def scores(self) -> Scores:
        p = self.prepared
        pred_train, pred_val = self.predict(p.X_train), self.predict(p.X_val)
        if self.is_classifier:
            return Scores("Accuracy", accuracy_score(p.y_train, pred_train),
                          accuracy_score(p.y_val, pred_val))
        return Scores(
            "R²", r2_score(p.y_train, pred_train), r2_score(p.y_val, pred_val),
            "RMSE", float(np.sqrt(mean_squared_error(p.y_train, pred_train))),
            float(np.sqrt(mean_squared_error(p.y_val, pred_val))),
        )

    def plot_png(self) -> bytes:
        return self.picture().png

    def picture(self) -> "TreePicture":
        """Draw the tree and record where each node's box is in the image."""
        leaves = sum(1 for n, _, _ in self._walk() if self._is_leaf(n))
        depth = max(d for _, d, _ in self._walk())
        width = min(max(10.0, leaves * 2.6), 40.0)
        height = max(5.0, (depth + 1) * 2.6)
        # A private figure with its own drawing surface, not matplotlib's shared
        # pyplot state: the app may draw for several browser sessions at once.
        fig = Figure(figsize=(width, height))
        FigureCanvasAgg(fig)
        ax = fig.add_subplot()
        result = self.tree.plot(ax=ax)
        # The library keeps the last figure on the tree (plot_result). Drop it so
        # it is not written into saved model files.
        self.tree.plot_result = None

        # The library shrinks the font until no boxes overlap. Pick the
        # resolution that turns that font into TEXT_PIXELS on screen.
        font_pt = result.get("fontsize") or 8.0
        dpi = min(200.0, max(60.0, TEXT_PIXELS * 72.0 / font_pt))
        fig.set_dpi(dpi)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        fig_width, fig_height = fig.canvas.get_width_height()

        # Each box's text starts with its node id ("Node ID : 5").
        boxes = {}
        for text in result["texts"]:
            found = _NODE_ID.search(text.get_text())
            if not found:
                continue
            extent = text.get_bbox_patch().get_window_extent(renderer)
            # Matplotlib measures from the bottom; images from the top.
            boxes[int(found.group(1))] = (extent.x0, fig_height - extent.y1,
                                          extent.x1, fig_height - extent.y0)

        # Use the image already drawn above. (Saving the figure to PNG would
        # draw the whole tree a second time, which is slow for big trees.)
        image = Image.frombuffer("RGBA", (fig_width, fig_height), fig.canvas.buffer_rgba(),
                                 "raw", "RGBA", 0, 1)

        # Crop to the boxes plus a margin, and move the boxes to match.
        margin = 24
        left = max(0, int(min(b[0] for b in boxes.values())) - margin)
        top = max(0, int(min(b[1] for b in boxes.values())) - margin)
        right = min(image.width, int(max(b[2] for b in boxes.values())) + margin)
        bottom = min(image.height, int(max(b[3] for b in boxes.values())) + margin)
        image = image.crop((left, top, right, bottom)).convert("RGB")
        boxes = {node: (x0 - left, y0 - top, x1 - left, y1 - top)
                 for node, (x0, y0, x1, y1) in boxes.items()}

        out = io.BytesIO()
        # Light compression: much faster, and for these pictures the file is no larger.
        image.save(out, format="PNG", compress_level=1)
        return TreePicture(png=out.getvalue(), width=image.width, height=image.height,
                           boxes=boxes)

    def fingerprint(self) -> str:
        """A short code that is the same for two trees that look the same.

        Used to draw each distinct tree only once: the original tree in step 3,
        the current tree in step 4 and a saved copy are often identical.
        """
        t = self.tree.model.tree_
        h = hashlib.sha1()
        for part in (t.children_left, t.children_right, t.feature, t.threshold,
                     t.n_node_samples, t.value):
            h.update(np.ascontiguousarray(part).tobytes())
        h.update(repr((self.prepared.target, list(self.tree.feature_names))).encode())
        return h.hexdigest()

    def classes_below(self, node: int) -> set:
        """Classifier: the classes predicted by the final groups below a node."""
        t = self.tree.model.tree_
        classes = self.tree.model.classes_
        found, stack = set(), [node]
        while stack:
            n = stack.pop()
            if t.children_left[n] == -1:
                found.add(classes[int(np.argmax(t.value[n]))])
            else:
                stack += [t.children_left[n], t.children_right[n]]
        return found

    def node_kind(self, node: int) -> str:
        """'split', 'pruned' (can be rebuilt) or 'leaf'."""
        if not self._is_leaf(node):
            return "split"
        return "pruned" if self._was_split(node) else "leaf"

    def leaf_count(self) -> int:
        return sum(1 for n, _, _ in self._walk() if self._is_leaf(n))
