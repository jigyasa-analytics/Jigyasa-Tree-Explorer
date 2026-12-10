# Jigyasa Tree Explorer

Jigyasa Tree Explorer is a web app for building, viewing, pruning and refining decision trees with the
[jigyasa_tree](https://github.com/jigyasa-analytics/jigyasa_tree) library,
without writing code. It is for data scientists and for business users who
don't code.

The app runs on your own laptop or on an internal company server, for one
person at a time. Uploaded data stays in the memory of the machine running the
app; it is not saved to disk or sent anywhere else.

**Version 1:** (10th December 2026), built on jigyasa_tree 0.1.4. Released under
the MIT License (see [License](#license)).

## What it does

| Step | What you do |
|---|---|
| 1. Load data | Upload one CSV or Excel file (.xlsx, choosing the sheet) and let the app set part of it aside for validation, or upload your own training and validation files. The app shows the first rows and how each column can be used. |
| 2. Set up and train | Choose the column to predict, classifier or regressor, the columns to use and the tree settings (basic and "More tree settings"), then train. |
| 3. View original tree | The tree as trained: its scores, more evaluation metrics (precision, recall, F1 and confusion matrix for classifiers), the tree picture, the details for each node, and the final groups with lift. This view does not change when the tree is edited. |
| 4. Prune nodes and rebuild tree | Click a node in the tree to prune it, or click a pruned node to get split suggestions and rebuild it with the split you choose (click a row in the suggestions table). Nodes can also be chosen from a list. Undo or reset at any time. Save and manage trees under a name. |
| 5. Saved trees & results | Compare the current and saved trees side by side. Select a saved tree, set the export settings (names of new columns and files), then download the decision rules (plain text and Python), the scored training/validation data, the leaf summary, the tree picture and the saved model. Score new data with one or more trees; a file that also has the target column is reported as test data. |

Both classification (predicting a category) and regression (predicting a
number) are supported.

## Start with one click

The quickest way, with no typing:

1. Install **Python 3.10 or newer** from <https://www.python.org/downloads/>.
   On Windows, tick **"Add python.exe to PATH"** during installation.
2. Unzip the app. The library file `jigyasa_tree-0.1.4-py3-none-any.whl` is
   included in the app folder (it can also sit in the folder above).
3. Double-click:
   - Windows: **`Start jigyasa_tree.py`** (the python.org installer makes
     .py files open with Python on a double-click; if Windows asks which app
     to use, choose Python)
   - Mac: **`Start jigyasa_tree.command`** (the first time, macOS may block it:
     right-click it, choose Open, then Open again)
   - Linux: run `./"Start jigyasa_tree.command"` in a terminal

The first start creates the app's own Python environment (the `.venv` folder),
installs everything it needs (needs the internet, a few minutes) and opens the
app in the browser. Later starts take a few seconds. Keep the black window
open while using the app; close it to stop the app. If the requirements or the
library file change (an update), the next start reinstalls automatically. To
start completely afresh, delete the `.venv` folder.

The Windows start file is a Python file, not a .bat file, because e-mail
services such as Gmail block .bat files, even inside a zip. The start files
only run `launch.py` (standard Python, no extra packages),
which does the setup and starts the app on the first free port from 8501. The
app still only answers on the computer it runs on.

The manual steps below do the same thing by hand.

## Requirements

- Python 3.10 or newer
- **jigyasa_tree 0.1.4 or newer**, the official release from
  [jigyasa-analytics/jigyasa_tree](https://github.com/jigyasa-analytics/jigyasa_tree)
  (commit `fd648c8`). A copy built from that commit is included in this folder
  (`jigyasa_tree-0.1.4-py3-none-any.whl`). The app checks the version when it
  starts; version 0.1.3 does not work.
- The Python packages in `requirements.txt` (Streamlit, pandas, scikit-learn,
  matplotlib, openpyxl and others), installed automatically by the Start file.

## Install (laptop)

1. Get this repository and open a terminal in its folder.

2. Create and switch on a virtual environment:

   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows
   source .venv/bin/activate       # Mac / Linux
   ```

3. Install the jigyasa_tree library (0.1.4). Use whichever applies:

   ```bash
   # from the file included in this folder (works offline)
   pip install jigyasa_tree-0.1.4-py3-none-any.whl

   # from TestPyPI (the extra index is needed for numpy, pandas and the rest)
   pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ jigyasa-tree==0.1.4

   # from GitHub
   pip install "git+https://github.com/jigyasa-analytics/jigyasa_tree.git@fd648c8"
   ```

   All three give the same code. Once the library is on PyPI, `pip install
   jigyasa-tree` will do.

4. Install the app's other requirements:

   ```bash
   pip install -r requirements.txt
   ```

## Install with conda

Use a separate conda environment (not base), with Python from conda and the
packages from pip:

```bash
conda create -n jigyasa python=3.12
conda activate jigyasa
pip install jigyasa_tree-0.1.4-py3-none-any.whl
pip install -r requirements.txt
streamlit run app.py
```

Or run `python launch.py` from Anaconda Prompt: it creates its own `.venv`
with conda's Python. Python 3.10 to 3.13 work; `requirements.txt` holds the
library's numpy rule (numpy < 1.25 on Python 3.10/3.11, numpy 2 on 3.12+).

## No internet (offline install)

On a computer with internet and the same OS and Python version:

```bash
pip download -d wheelhouse jigyasa_tree-0.1.4-py3-none-any.whl -r requirements.txt
```

Copy the `wheelhouse` folder into the app folder on the offline computer. The
start files then install from it without the internet, or by hand:
`pip install --no-index --find-links wheelhouse jigyasa_tree-0.1.4-py3-none-any.whl -r requirements.txt`.

The full installation and user guide (Word) covers proxies, package mirrors,
servers, reverse proxies and troubleshooting in detail.

## Run

```bash
streamlit run app.py
```

Then open <http://localhost:8501> in your browser. To try the app without your
own data, open "No file at hand? Try a sample." on the first step.

## Run on an internal server

By default the app only answers on the computer it runs on
(`.streamlit/config.toml` sets `address = "localhost"`). To make it reachable
from other computers on the company network:

```bash
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

Before doing this, read the points below. The app is built for confidential
data, but the server setup decides who can reach it.

- **There is no login in the app.** Anyone who can reach the server's address
  can use it. Restrict access with the company network, VPN or firewall, or put
  the app behind a reverse proxy that requires a company login.
- **Use HTTPS** through that reverse proxy, so data is encrypted on its way to
  the server.
- **Never expose it to the public internet.**
- Each browser session has its own data and tree; sessions do not see each
  other's data. The app is designed for one person at a time; several people can
  use it at once, but each session holds its data in the server's memory.

## Sharing the app

To send the app to someone, or to put it on GitHub or a shared drive, share a
**clean copy** of the folder, never the folder you have been running the app
from:

1. Copy the app folder.
2. In the copy, delete `.venv`, `wheelhouse` (unless the other computer needs
   an offline install and has the same OS and Python version), `.pytest_cache`
   and every `__pycache__` folder. They are created on your computer when the
   app runs or is tested, and only work there: a copied `.venv` points to
   *your* Python, so on the other computer the app fails with
   "No Python at ...". (If that happens, delete `.venv` on that computer and
   start again.)
3. Zip the copy. A clean zip is well under 1 MB.

E-mail services may hold back zips that contain scripts. A link to the zip on
Google Drive, OneDrive or GitHub is more reliable than an attachment.
`.gitignore` already leaves these folders out of a Git repository.

## Confidential data

- Uploaded files are kept in memory only and are gone when the browser tab is
  closed or the app stops. Nothing is written to disk, except the model file,
  which is written to a temporary folder and deleted straight after it is read
  for download.
- Streamlit's usage statistics are turned off (`gatherUsageStats = false`), so
  the app sends nothing to Streamlit.
- Do not commit data files or saved models to this repository; `.gitignore`
  excludes `*.pkl`.
- **Saved model files (.pkl) can run code when they are opened.** Only open
  model files from people you trust. The app never loads model files, it only
  creates them.

## Tree settings

"Tree settings" has the main choices: maximum depth (1 to 8), smallest final
group (% of training rows) and the split quality measure. The screen explains
the chosen measure under the box, and "What do these mean?" compares them all:

| Measure | Meaning |
|---|---|
| Entropy (`entropy`, default for classification) | Uncertainty about the class left in a group; the library's suggestions use it too |
| Gini impurity (`gini`) | How mixed the classes are; very similar trees to entropy, slightly faster |
| Log loss (`log_loss`) | Same splits as entropy for trees |
| Squared error (`squared_error`, default for regression) | Distance from the group average, large differences count heavily; predicts the average |
| Friedman's squared error (`friedman_mse`) | Squared error favouring groups with clearly different averages; usually the same tree |
| Absolute error (`absolute_error`) | Distance from the group median; predicts the median; robust to extreme values, slower |
| Poisson deviance (`poisson`) | For counts; target must be non-negative and not all zero |

"More tree settings" adds scikit-learn settings that the library passes on to
the tree. Their defaults leave the tree unchanged:

| Setting in the app | scikit-learn parameter |
|---|---|
| Smallest group that may be split (%) | `min_samples_split` |
| Maximum number of final groups | `max_leaf_nodes` |
| Minimum improvement for a split | `min_impurity_decrease` |
| Cost-complexity pruning strength | `ccp_alpha` |
| Variables considered at each split | `max_features` |
| How split points are chosen | `splitter` |
| Random seed | `random_state` (default 42) |

Not offered, on purpose:

- `class_weight`: the library then shows weighted class counts instead of row
  counts in the tree picture and the split suggestions, which is misleading.
- `min_weight_fraction_leaf`: needs row weights, which the library's `fit`
  does not take; without them it repeats the smallest final group setting.
- `monotonic_cst`: needs a choice per column and does not work for more than
  two classes.

## Saved trees

In step 4, "Save and manage trees" saves the tree as it is now under a name.
Later edits, undo, reset or retraining do not change a saved tree. In step 5,
select a saved tree for the downloads, compare it, or score new data with it.
"Open for editing" in step 4 makes a copy of a saved tree the current tree.
There is no fixed limit on the number of saved trees; each one is a small
copy of the tree that shares the data with the others. Saved trees live in
the browser session's memory like everything else and are gone when the tab
is closed.

## Names of the new columns and files

In step 5, "Export settings" sets, for the selected tree:

- the **prefix** of the node columns (the library uses `NO`: NO0, NO1, ...;
  choose for example `N` or `M`) and whether the numbers are **zero-padded**
  (N01, N02, ...);
- the names of the final group, prediction, train/validation and scored
  columns;
- the names of the six downloaded files.

The Python rules file uses the chosen node column names too.

**Overwrite warnings.** Before any column is created, the app compares the
new column names with the columns already in the data:

- If the training data or the uploaded new data already has a column with one
  of the new names (for example the file has `N06` and the prefix is `N` with
  zero-padding), the app names the columns, suggests a prefix that is free
  (for example `M`), and creates nothing until the name is changed or
  "Overwrite these columns anyway" is ticked.
- When scoring with several trees, each tree gets its own prefix and column
  names (the table under "Trees to score with"). If two trees would create the
  same column, the app stops and asks for different names, so one tree's
  columns can never replace another's.
- Invalid names (a prefix that does not start with a letter, empty names, the
  same name twice) are refused.

## Checking the results against the library

The app's results are checked against the jigyasa_tree library in the
automated tests, not on screen. `jigyasa_app/verify.py` builds the same tree a
second time with the library alone (same data and settings, with the edits
repeated through the library's own `prune`, `suggest_splits` and
`create_subtree`) and compares the tree structure, both rule files, the
labelled data, the node counts, the scores, the leaf summary, the confusion
matrix and per-class scores, and the scored data with the library's results.
`tests/test_naming_and_check.py` runs it on both samples, with edits, custom
column names and several tree settings, and also runs the standalone check
script that `verify.check_kit` writes.

## Evaluating and comparing trees

**Per-class scores (classifiers).** Under the scores in steps 3 and 4, "More
evaluation metrics" shows, for the validation or the training rows:

- **Balanced accuracy**: the average of each class's recall. Unlike accuracy,
  it is not flattered by a common class (a tree that always predicts the most
  common class scores 1 ÷ number of classes).
- **Precision, recall and F1 per class**, with averages. Precision: of the rows
  predicted as a class, the share that really are. Recall: of the rows that
  really are a class, the share the tree finds. F1 balances the two.
- **Confusion matrix**: actual class in each row, predicted class in each
  column; the diagonal holds the correct predictions.

**Leaf summary with lift.** "Final groups" in step 3 lists every final group of
the original tree
with its rule, its size (rows and share of rows) and, for the training and
validation rows:

- classifiers: the rate of a chosen class in the group (default: the least
  common class, usually the one of interest) and its **lift** = group rate ÷
  overall rate;
- regressors: the mean of the target in the group and its lift = group mean ÷
  overall mean.

A lift of 2 means twice the overall level. Groups are sorted by lift on the
training rows, with running totals ("the top 20% of rows hold 60% of the
class"). Similar lift on the validation rows means the group holds up on new
data. The download in step 5 (for any saved tree) has the rate and lift of
every class.

**Compare trees.** When trees are saved, steps 4 and 5 show the current and
saved trees side by side: final groups, depth, edits, accuracy (and balanced
accuracy) or R² and RMSE on training and validation rows, and the data each
was trained on. When all trees predict the same target from the same data, the
app names the one with the best validation score (on a tie, the simpler one).

## Using the tree picture

- **Click a node** in step 4 to select it. A panel under the tree then offers:
  - **Prune node N** for a node that splits;
  - **Get suggestions for node N** for a pruned node (the suggestions and the
    Rebuild button appear below the list);
  - an explanation for a final group (leaf), which has nothing to prune.
- **Hover** over a box to see its node number, row count, result and path.
- **Scroll** or use **+ / −** to zoom (zooming glides smoothly and centres on
  the pointer), **drag** to move, **Fit** or **double-click** to see the whole
  tree again. Your zoom is kept when you click a node; it resets when the tree
  changes.
- The picture is shown by a small viewer that is part of this repository
  (`jigyasa_app/tree_viewer/`); it loads nothing from the internet.
- The same actions are available from the lists under "Or choose from a list".
- **After pruning**, a message in the same box says how many training and
  validation rows changed prediction, with the validation score before and
  after. When every final group below the node predicted the same class (or
  value), no prediction changes, so the scores stay exactly the same: the tree
  is only simpler. For a classification tree, the panel already says so when
  such a node is selected.

## Speed

Drawing the tree picture is the slowest part of the app (the library lays out
every box and fits the font so that nothing overlaps; about 1 second for a
tree of depth 3, more for deeper trees). Each distinct tree is drawn only once
per browser session: the original tree in step 3, the current tree in step 4
and the saved trees in step 5 share their pictures, and Undo brings back a
picture already drawn. Moving between steps therefore takes well under a
second; only training, pruning and rebuilding draw a new picture.

## Data rules

- **CSV or Excel** (.xlsx or .xlsm), with the column names in the first row and
  unique column names. For a workbook with several sheets, the app asks which
  sheet to use. Blank rows and columns around the data are ignored. Old `.xls`
  files must be saved as .xlsx or CSV first.
- **Numeric columns** are used as they are.
- **Own training and validation files:** both need the same columns,
  including the target (extra columns in the validation file are ignored).
  Text values are converted using the training file only; a value that
  appears only in the validation file is treated as matching none of the
  known values, as for new data.
- **Text columns** with up to 20 different values can be converted: each value
  becomes its own 0/1 column, named like `region = North`. Text columns with more
  values (for example IDs or free text) are left out.
- **Blank values:** the library cannot use rows with blanks in the chosen
  columns. The app offers to remove those rows and says how many there are;
  alternatively, leave out the columns with blanks.
- **Column names like `NO1`** (NO followed by a number) are reserved by the
  library for its node columns. Rename them in the CSV. (This is about the
  input data; the columns the app creates can use any prefix, see above.)
- **Scored training/validation data vs scored new data:** the first is the
  training and validation rows the tree was built from, with their real target
  values next to the predictions (for reviewing the tree). The second is a new
  file uploaded in step 5 with the tree's predictions added (for applying the
  tree). If the new file also has the target column (a test or holdout file),
  the target is kept unchanged and the app shows how well each tree predicts
  it. The results screen explains this too.
- **Scoring new data:** the new CSV needs the same columns as the training data
  (the target column is not needed). Rows with blanks in needed columns are kept
  but left unscored (`scored = False`). A text value not seen in training is
  scored as matching none of the known values, and the app warns about it.

## Limitations

- The text in the tree picture is small when a large tree is shown whole; zoom
  in to read the boxes, or hover over a box to see its details.
- Rebuilding a pruned node adds one split, and only nodes that split in the
  original tree can be rebuilt (a library rule).
- Split suggestions are ranked by the tree's own split quality measure and need
  at least 5% of the node's rows on each side, as the library does by default.
  Both can be changed under "Suggestion settings" in step 4; the choice is
  recorded with each rebuild.
- Maximum depth in the app is 8, to keep the tree picture usable.
- The saved model expects the converted column names (for example
  `region = North`). To use it on new data outside the app, prepare the data the
  same way, or score it in the app.
- Very large files are limited by the machine's memory (Excel files are slower to read than CSV). The upload limit is
  200 MB (`maxUploadSize` in `.streamlit/config.toml`).

## Tests

```bash
pip install pytest
pytest
```

104 tests cover reading CSV and Excel files, data preparation, tree editing (prune, suggest with chosen settings, rebuild, undo,
reset), the clickable tree picture, the extra tree settings, saved trees,
column and file naming, overwrite warnings, scoring with several trees, the
per-class scores, the leaf summary and lift, the tree comparison, the one-click
launcher's helpers, the downloads, the check against the library (including running the check kit's
script on its own), and click-throughs of every screen for both a
classification and a regression sample, plus a check that the app refuses
library versions without the fixes. They also check that each distinct tree
is drawn only once, that a new step opens at its top, and the message shown
after pruning.

## Project layout

```
app.py                  the Streamlit screens
launch.py               one-click setup and start (used by the two Start files)
Start jigyasa_tree.py       double-click to start (Windows)
Start jigyasa_tree.command  double-click to start (Mac)
jigyasa_tree-0.1.4-py3-none-any.whl  the jigyasa_tree library (official 0.1.4)
jigyasa_app/
    data_prep.py        reading CSV and Excel, column checks, conversion, split
    evaluation.py       per-class scores, leaf summary with lift, tree comparison
    tree_ops.py         training, editing, undo, node table, scores, picture
    exports.py          rules, labelled data, scoring new data, model file
    naming.py           names of new columns and files, overwrite checks
    verify.py           check against the library, check kit
    viewer.py           the tree picture viewer (Streamlit component)
    tree_viewer/        the viewer's web page (no internet needed)
sample_data/            two sample datasets and new rows for scoring
tests/                  automated tests
.streamlit/config.toml  private-by-default settings
requirements.txt        the Python packages the app needs
pyproject.toml          test settings
.gitignore              files never to commit (environments, models, data)
README.md               this file
LICENSE                 the MIT License
```

## License

Jigyasa Tree Explorer is released under the **MIT License**, the same license as
the jigyasa_tree library. See the [LICENSE](LICENSE) file. You may use, copy,
change and share the app, including for commercial work, as long as the
copyright notice and the license text are kept with it. The app comes with no
warranty.

Other software:

- **jigyasa_tree** (the included `.whl` file) is © Jigyasa Analytics, MIT
  License.
- The packages in `requirements.txt` are installed from PyPI under their own
  open-source licenses (Streamlit: Apache 2.0; pandas, NumPy, scikit-learn,
  matplotlib and others: BSD-style or similar). They are not included in this
  folder.

Sample data:

- `iris_classification.csv`: Fisher's Iris data (1936), public domain, with an
  invented `region` column added to show text columns.
- `diabetes_regression.csv` and `diabetes_new_rows.csv`: the diabetes data of
  Efron, Hastie, Johnstone and Tibshirani (2004), as distributed with
  scikit-learn, in original units (sex written as M or F); a few values are
  left blank on purpose to show how blanks are handled.
