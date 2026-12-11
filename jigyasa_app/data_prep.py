"""Load a CSV or Excel file and turn it into data the jigyasa_tree library accepts.

The library needs numeric features with no blank or infinite values. This
module checks each column, lets the user convert text columns with a few
categories into 0/1 columns, removes incomplete rows when asked, and splits
the data into training and validation sets.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# A text column with more distinct values than this is not converted.
MAX_CATEGORIES = 20
# Column names the library reserves for its node flags (NO0, NO1, ...).
RESERVED_NAME = re.compile(r"^NO\d+$")
# Fewer complete rows than this cannot be split and trained sensibly.
MIN_ROWS = 10


EXCEL_TYPES = ("xlsx", "xlsm")
FILE_TYPES = ["csv", *EXCEL_TYPES]


def is_excel(name: str) -> bool:
    return str(name).lower().rsplit(".", 1)[-1] in EXCEL_TYPES


def _source(source):
    """Uploaded files are read more than once (sheet list, then data)."""
    if hasattr(source, "getvalue"):
        return io.BytesIO(source.getvalue())
    return source


def excel_sheets(source) -> list[str]:
    """Names of the sheets in an Excel workbook, in workbook order."""
    try:
        with pd.ExcelFile(_source(source), engine="openpyxl") as book:
            return [str(name) for name in book.sheet_names]
    except Exception as exc:  # openpyxl raises several types for broken files
        raise ValueError(f"The file could not be read as an Excel workbook: {exc}") from exc


def read_table(source, name: str | None = None, sheet: str | None = None) -> pd.DataFrame:
    """Read a CSV or Excel (.xlsx, .xlsm) file and clean the header.

    name: the file name, used to tell CSV from Excel (default: the source's name).
    sheet: the Excel sheet to read (default: the first sheet).
    """
    name = name or getattr(source, "name", None) or str(source)
    if is_excel(name):
        try:
            df = pd.read_excel(_source(source), sheet_name=sheet or 0, engine="openpyxl")
        except ValueError as exc:
            raise ValueError(f"The sheet could not be read: {exc}") from exc
        except Exception as exc:
            raise ValueError(f"The file could not be read as an Excel workbook: {exc}") from exc
        if df.empty and not len(df.columns):
            raise ValueError("The sheet is empty.")
        where = f"The sheet '{sheet}'" if sheet else "The sheet"
        # Excel often has blank rows and columns around the data.
        df = df.dropna(how="all")
        df = df.loc[:, ~(df.columns.astype(str).str.startswith("Unnamed:")
                         & df.isna().all().to_numpy())]
    elif str(name).lower().endswith(".xls"):
        raise ValueError("Old Excel files (.xls) are not supported. Open the file in Excel and "
                         "save it as .xlsx, or as CSV.")
    else:
        try:
            df = pd.read_csv(_source(source))
        except pd.errors.EmptyDataError as exc:
            raise ValueError("The CSV file is empty.") from exc
        except (pd.errors.ParserError, UnicodeDecodeError) as exc:
            raise ValueError(f"The file could not be read as CSV: {exc}") from exc
        where = "The CSV file"

    if df.empty:
        raise ValueError(f"{where} has a header but no rows.")

    df.columns = [str(col).strip() for col in df.columns]
    duplicates = sorted({col for col in df.columns if list(df.columns).count(col) > 1})
    if duplicates:
        raise ValueError(f"Column names must be unique. Repeated: {duplicates}")
    return df.reset_index(drop=True)


def read_csv(source) -> pd.DataFrame:
    """Read a CSV from a path or an uploaded file (kept for existing callers)."""
    return read_table(source, name=getattr(source, "name", None) or "data.csv")


@dataclass
class ColumnReport:
    """How each candidate feature column can be used."""

    numeric: list[str] = field(default_factory=list)
    text: list[str] = field(default_factory=list)
    unusable: dict[str, str] = field(default_factory=dict)
    blanks: dict[str, int] = field(default_factory=dict)

    def summary_table(self, df: pd.DataFrame, target: str | None = None) -> pd.DataFrame:
        rows = []
        for col in df.columns:
            if col == target:
                status = "Target (what the tree predicts)"
            elif col in self.numeric:
                status = "Used as a number"
            elif col in self.text:
                status = "Text: can be converted to 0/1 columns"
            else:
                status = f"Not usable: {self.unusable.get(col, '')}"
            rows.append({
                "Column": col,
                "Blank values": int(df[col].isna().sum()),
                "Distinct values": int(df[col].nunique(dropna=True)),
                "How it is used": status,
            })
        return pd.DataFrame(rows)


def _is_number(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series)


def analyse_columns(df: pd.DataFrame, target: str | None) -> ColumnReport:
    """Sort every column except the target into numeric, text or unusable."""
    report = ColumnReport()
    for col in df.columns:
        if col == target:
            continue
        series = df[col]
        report.blanks[col] = int(series.isna().sum())
        if series.isna().all():
            report.unusable[col] = "every value is blank"
        elif _is_number(series):
            report.numeric.append(col)
        else:
            distinct = series.nunique(dropna=True)
            if distinct <= MAX_CATEGORIES:
                report.text.append(col)
            else:
                report.unusable[col] = (
                    f"text with {distinct} different values "
                    f"(more than {MAX_CATEGORIES}, too many to convert)"
                )
    return report


def suggest_model_type(target: pd.Series) -> str:
    """Guess classifier or regressor from the target column."""
    values = target.dropna()
    if not _is_number(values) or pd.api.types.is_bool_dtype(values):
        return "classifier"
    whole_numbers = bool(np.all(np.mod(values.astype(float), 1) == 0))
    if whole_numbers and values.nunique() <= MAX_CATEGORIES:
        return "classifier"
    return "regressor"


@dataclass
class FeatureSpec:
    """Everything needed to turn new data into the same feature columns."""

    numeric: list[str]
    text_categories: dict[str, list[str]]
    feature_names: list[str]


@dataclass
class PreparedData:
    train_data: pd.DataFrame
    val_data: pd.DataFrame
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    target: str
    model_type: str
    spec: FeatureSpec
    rows_used: int
    rows_removed: int


def dummy_name(column: str, category: str) -> str:
    return f"{column} = {category}"


def _encode_text(frame: pd.DataFrame, text_categories: dict[str, list[str]]) -> pd.DataFrame:
    columns = {}
    for col, categories in text_categories.items():
        values = frame[col].astype(str)
        for category in categories:
            columns[dummy_name(col, category)] = (values == category).astype(int)
    return pd.DataFrame(columns, index=frame.index)


def _check_names(names: list[str]) -> None:
    reserved = [name for name in names if RESERVED_NAME.match(name)]
    if reserved:
        raise ValueError(
            f"Column names {reserved} are reserved by jigyasa_tree for its node "
            "flags (NO followed by a number). Rename them in the CSV and upload it again."
        )
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Converting text columns created repeated column names: {duplicates}")


def prepare(
    df: pd.DataFrame,
    target: str,
    model_type: str,
    numeric_cols: list[str],
    text_cols: list[str],
    val_fraction: float = 0.2,
    drop_blank_rows: bool = True,
    seed: int = 42,
    validation_rows: pd.Series | None = None,
) -> PreparedData:
    """Build the training and validation data for the chosen columns.

    validation_rows: optional True/False per row of df. When given, the rows
    marked True are the validation data and the rest the training data (the
    user's own split); otherwise val_fraction of the rows are set aside at
    random.
    """
    if model_type not in ("classifier", "regressor"):
        raise ValueError("Model type must be 'classifier' or 'regressor'.")
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' is not in the data.")
    if not numeric_cols and not text_cols:
        raise ValueError("Choose at least one column for the tree to use.")
    if target in numeric_cols or target in text_cols:
        raise ValueError("The target column cannot also be used as a feature.")

    if validation_rows is not None:
        validation_rows = pd.Series(validation_rows, index=df.index).astype(bool)
    work = df[numeric_cols + text_cols + [target]].copy()
    if numeric_cols:
        work[numeric_cols] = work[numeric_cols].replace([np.inf, -np.inf], np.nan)
    if model_type == "regressor":
        if not _is_number(work[target]) or pd.api.types.is_bool_dtype(work[target]):
            raise ValueError(
                f"A regression target must contain numbers; '{target}' does not. "
                "Choose 'Classifier' or a numeric target."
            )
        work[target] = work[target].replace([np.inf, -np.inf], np.nan)

    incomplete = work.isna().any(axis=1)
    removed = int(incomplete.sum())
    if removed and not drop_blank_rows:
        raise ValueError(
            f"{removed} rows have blank or infinite values in the chosen columns. "
            "The library cannot use them: tick 'Remove rows with blank values' "
            "or leave out the columns with blanks."
        )
    work = work[~incomplete]
    if validation_rows is not None:
        validation_rows = validation_rows[~incomplete]
        if not validation_rows.any() or validation_rows.all():
            which = "validation" if not validation_rows.any() else "training"
            raise ValueError(f"No complete rows are left in the {which} data after removing "
                             "rows with blank values.")
    if len(work) < MIN_ROWS:
        raise ValueError(
            f"Only {len(work)} complete rows are left; at least {MIN_ROWS} are needed."
        )

    # Text values become columns; with the user's own split, only values seen in the
    # training rows count, as for new data.
    known = work if validation_rows is None else work[~validation_rows]
    text_categories = {
        col: sorted(known[col].astype(str).unique().tolist()) for col in text_cols
    }
    features = work[numeric_cols].copy()
    for col in numeric_cols:
        if pd.api.types.is_bool_dtype(features[col]):
            features[col] = features[col].astype(int)
    if text_cols:
        features = pd.concat([features, _encode_text(work, text_categories)], axis=1)

    feature_names = list(features.columns)
    _check_names(feature_names + [target])
    if target in feature_names:
        raise ValueError(f"A converted column is named like the target '{target}'.")

    data = features.copy()
    data[target] = work[target]

    stratify = None
    if model_type == "classifier":
        counts = (data if validation_rows is None else data[~validation_rows])[target].value_counts()
        if len(counts) < 2:
            raise ValueError("The target has only one value in the training data; a tree "
                             "needs at least two.")
        if counts.min() >= 2:
            stratify = data[target]

    if validation_rows is not None:
        train_data, val_data = data[~validation_rows], data[validation_rows]
    else:
        try:
            train_data, val_data = train_test_split(
                data, test_size=val_fraction, random_state=seed, stratify=stratify
            )
        except ValueError:
            # Too few rows of some class for a balanced split: split without it.
            train_data, val_data = train_test_split(data, test_size=val_fraction,
                                                    random_state=seed)

    return PreparedData(
        train_data=train_data,
        val_data=val_data,
        X_train=train_data[feature_names],
        y_train=train_data[target],
        X_val=val_data[feature_names],
        y_val=val_data[target],
        target=target,
        model_type=model_type,
        spec=FeatureSpec(numeric=list(numeric_cols), text_categories=text_categories,
                         feature_names=feature_names),
        rows_used=len(work),
        rows_removed=removed,
    )


def combine_train_validation(train: pd.DataFrame, val: pd.DataFrame
                             ) -> tuple[pd.DataFrame, pd.Series]:
    """Put the user's training and validation files into one table.

    Returns the combined table (training rows first) and a True/False series
    marking the validation rows. The validation file must have every column
    of the training file; extra columns in it are ignored.
    """
    missing = [col for col in train.columns if col not in val.columns]
    if missing:
        raise ValueError("The validation file is missing columns that the training file has: "
                         + ", ".join(map(str, missing)))
    mixed = [col for col in train.columns
             if _is_number(train[col]) and val[col].notna().any() and not _is_number(val[col])]
    if mixed:
        raise ValueError("These columns hold numbers in the training file but text in the "
                         "validation file: " + ", ".join(map(str, mixed)))
    combined = pd.concat([train, val[list(train.columns)]], ignore_index=True)
    is_val = pd.Series([False] * len(train) + [True] * len(val), index=combined.index)
    return combined, is_val


@dataclass
class NewDataFeatures:
    features: pd.DataFrame
    complete: pd.Series
    unseen: dict[str, int]


def features_for_new_data(df: pd.DataFrame, spec: FeatureSpec) -> NewDataFeatures:
    """Turn a new CSV into the training feature columns, row by row.

    Rows with a blank or non-numeric value in a needed column are marked as
    incomplete instead of failing the whole file.
    """
    needed = spec.numeric + list(spec.text_categories)
    missing = [col for col in needed if col not in df.columns]
    if missing:
        raise ValueError(f"The new data is missing columns the tree needs: {missing}")

    numeric = df[spec.numeric].apply(pd.to_numeric, errors="coerce") if spec.numeric else (
        pd.DataFrame(index=df.index))
    numeric = numeric.replace([np.inf, -np.inf], np.nan)

    unseen = {}
    for col, categories in spec.text_categories.items():
        values = df[col].dropna().astype(str)
        count = int((~values.isin(categories)).sum())
        if count:
            unseen[col] = count

    text_part = _encode_text(df, spec.text_categories) if spec.text_categories else (
        pd.DataFrame(index=df.index))
    features = pd.concat([numeric, text_part], axis=1)[spec.feature_names]

    complete = features.notna().all(axis=1)
    if spec.text_categories:
        complete &= df[list(spec.text_categories)].notna().all(axis=1)
    return NewDataFeatures(features=features, complete=complete, unseen=unseen)
