"""Names of the columns and files the app creates, and checks that new column
names do not overwrite columns that already exist.

The library names its node columns NO0, NO1, ... The user can choose another
prefix (for example N or M) and zero-padded numbers (N01, N02, ...), so the
columns of several trees can sit side by side in one file without replacing
each other or the user's own columns.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

LIBRARY_NODE = re.compile(r"^NO(\d+)$")
PREFIX_OK = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,19}$")
MAX_NAME = 64
_BAD_FILE_CHARS = re.compile(r'[\\/:*?"<>|\x00-\x1f]')
# Prefixes offered when the chosen one would overwrite columns.
_SPARE_PREFIXES = ["N", "M", "P", "Q", "R", "S", "T", "K", "CART", "NODE", "TREE"]


@dataclass(frozen=True)
class Naming:
    """The names of the columns one tree adds to a data file."""

    prefix: str = "NO"
    pad: bool = False
    width: int = 2
    leaf: str = "leaf_node"
    prediction: str = "prediction"
    scored: str = "scored"
    dataset: str = "dataset"

    def node(self, number: int) -> str:
        return f"{self.prefix}{number:0{self.width}d}" if self.pad else f"{self.prefix}{number}"

    def rename_map(self, columns) -> dict:
        """Library node column names (NO3) -> the chosen names (N03)."""
        out = {}
        for col in columns:
            match = LIBRARY_NODE.match(str(col))
            if match:
                out[col] = self.node(int(match.group(1)))
        return out

    def rename_rule(self, rule: str) -> str:
        """Rewrite the node column names inside one of the library's rule strings."""
        return re.sub(r"'NO(\d+)'", lambda m: repr(self.node(int(m.group(1)))), rule)


def node_width(session) -> int:
    """Digits used for zero-padded node numbers: at least 2, enough for every node."""
    count = max(session.tree.model.tree_.node_count, session.tree.org_model.tree_.node_count)
    return max(2, len(str(count - 1)))


def default_naming(session, index: int = 0) -> Naming:
    """The library's names for the first tree; prefixed names for the others."""
    width = node_width(session)
    if index == 0:
        return Naming(width=width)
    prefix = _SPARE_PREFIXES[(index - 1) % len(_SPARE_PREFIXES)]
    return Naming(prefix=prefix, width=width, leaf=f"{prefix}_leaf_node",
                  prediction=f"{prefix}_prediction", scored=f"{prefix}_scored",
                  dataset=f"{prefix}_dataset")


def planned_columns(session, naming: Naming, kind: str) -> list[str]:
    """Every column a tree will add: 'scoring' for new data, 'labelled' for labelled data."""
    nodes = sorted(node for node, _, _ in session._walk())
    extra = [naming.scored] if kind == "scoring" else [naming.dataset]
    return extra + [naming.leaf, naming.prediction] + [naming.node(n) for n in nodes]


def naming_errors(naming: Naming, columns: list[str]) -> list[str]:
    """Problems with one tree's names that must be fixed before creating columns."""
    errors = []
    if not PREFIX_OK.match(naming.prefix):
        errors.append(f"Prefix '{naming.prefix}' is not valid: start with a letter and use only "
                      "letters, digits and _ (up to 20 characters).")
    for col in columns:
        if not col.strip():
            errors.append("A column name is empty.")
            break
        if len(col) > MAX_NAME:
            errors.append(f"Column name '{col[:20]}...' is longer than {MAX_NAME} characters.")
    seen, dupes = set(), []
    for col in columns:
        if col in seen and col not in dupes:
            dupes.append(col)
        seen.add(col)
    if dupes:
        errors.append("These names are used twice for the same tree: " + ", ".join(dupes)
                      + ". Choose different names, or a prefix that does not match them.")
    return errors


def clashes(planned: list[str], existing) -> list[str]:
    """Planned new columns that already exist in the data, in data order."""
    planned_set = set(planned)
    return [col for col in existing if col in planned_set]


def shared_between(plans: dict[str, list[str]]) -> dict[str, list[str]]:
    """Column names that two or more trees would both create: name -> tree names."""
    owners: dict[str, list[str]] = {}
    for tree_name, cols in plans.items():
        for col in dict.fromkeys(cols):
            owners.setdefault(col, []).append(tree_name)
    return {col: names for col, names in owners.items() if len(names) > 1}


def free_prefix(existing, taken=()) -> str:
    """A prefix whose node columns cannot clash with the existing columns."""
    existing = [str(c) for c in existing]
    for prefix in _SPARE_PREFIXES + [f"T{i}_" for i in range(1, 100)]:
        if prefix in taken:
            continue
        pattern = re.compile(rf"^{re.escape(prefix)}\d+$")
        if not any(pattern.match(col) for col in existing):
            return prefix
    return "TREE_"


def file_name(text: str, extension: str, default: str) -> str:
    """A safe file name from what the user typed, with the right extension."""
    name = _BAD_FILE_CHARS.sub("_", (text or "").strip()).strip(" .")
    if not name:
        name = default
    if not name.lower().endswith(extension):
        name += extension
    return name
