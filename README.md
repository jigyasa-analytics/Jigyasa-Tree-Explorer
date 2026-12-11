# Jigyasa Tree Explorer

Jigyasa Tree Explorer is an interactive application for building, visualising,
editing, pruning and comparing decision trees without writing code.

Built on the [Jigyasa Tree](https://github.com/jigyasa-analytics/jigyasa_tree)
Python library, it enables data scientists, analysts and business users to
create explainable machine learning models and refine them through a visual
interface.

The application runs on a local computer or an internal company server, for one
person at a time. Uploaded data stays in the memory of the machine running the
app; it is not saved to disk or sent to any external service.

**Version 1:** 10th December 2026
**Built on:** Jigyasa Tree 0.1.4
**License:** Apache License 2.0

## Contents

- [Key features](#key-features)
- [The five steps](#the-five-steps)
- [System requirements](#system-requirements)
- [Quick start](#quick-start)
- [Manual installation](#manual-installation)
- [Supported data](#supported-data)
- [Evaluation and comparison](#evaluation-and-comparison)
- [Privacy and security](#privacy-and-security)
- [Running on an internal server](#running-on-an-internal-server)
- [Sharing the app](#sharing-the-app)
- [Current limitations](#current-limitations)
- [Troubleshooting](#troubleshooting)
- [Testing](#testing)
- [Project structure](#project-structure)
- [License](#license)
- [Trademarks](#trademarks)
- [Third-party software](#third-party-software)
- [About Jigyasa Analytics](#about-jigyasa-analytics)

## Key features

**Build decision trees**
- Classification and regression
- CSV and Excel data
- One file split into training and validation data by the app, or your own
  training and validation files
- Tree settings: maximum depth, smallest group size, split quality measure,
  and seven optional settings for finer control

**Explore the tree visually**
- Interactive tree picture: zoom, pan, fit to screen
- Hover over a node to see its details
- Details for every node, and a leaf summary with lift

**Refine the tree**
- Prune branches with a click
- Get split suggestions from the Jigyasa Tree library for a pruned node
- Rebuild the node with the split you choose
- Undo, reset to the original tree, and a full history of changes

**Compare alternative trees**
- Save several versions of a tree
- Compare their training and validation scores, number of final groups, depth
  and number of edits side by side
- See which tree has the best validation score

**Export results**
- Decision rules in plain words (IF ... THEN ...)
- Python rules that add a 0/1 column for every node to a pandas DataFrame
- Scored training/validation data and scored new data
- The model file, the tree picture, and the leaf summary with lift

**Privacy first**
- Runs on your own computer or company server
- No external APIs and no cloud services
- Usage statistics turned off
- Data stays in memory and under your control

## The five steps

The app shows five steps on the left of the screen. Go through them in order;
you can return to any step at any time.

| Step | What you do |
|---|---|
| 1. Load data | Upload one CSV or Excel file (the app sets part of it aside for validation), or a training file and a validation file, or try a built-in sample. |
| 2. Set up and train | Choose the column to predict, classifier or regressor, the columns to use and the tree settings, then train the tree. |
| 3. View original tree | Scores, more evaluation metrics, the zoomable tree picture, details for each node, and the leaf summary with lift. This view never changes when the tree is edited. |
| 4. Prune nodes and rebuild tree | Prune nodes, rebuild them from split suggestions, undo or reset, and save and compare trees. |
| 5. Saved trees & results | Choose a saved tree, set the names of new columns and files, download the results, and score new data (including test data). |

## System requirements

| Requirement | Details |
|---|---|
| Python | 3.10, 3.11, 3.12 or 3.13 (3.12 recommended). Python 3.14 has not been tested yet. Check the version with `python --version`. |
| Operating system | Windows and Linux (tested). macOS is supported by the start file but has not been tested yet. |
| Web browser | A current version of Google Chrome or Microsoft Edge (tested). Firefox and Safari are supported by Streamlit but have not been tested with this app. |
| Internet | Needed once, for the first setup, which downloads the required packages from PyPI. After that the app runs without the internet. An offline installation is also possible (see [Manual installation](#manual-installation)). |
| Disk space | About 800 MB for the app's own Python environment (`.venv`). |
| Memory | Grows with the size of the data and the tree. At least 8 GB of RAM is recommended for large files. Uploads are limited to 200 MB per file. |

## Quick start

1. Install **Python 3.10 or newer** from [python.org](https://www.python.org/downloads/)
   (on Windows, tick "Add python.exe to PATH" during installation).
2. Download the repository (**Code → Download ZIP**) or clone it, and extract it
   to a **permanent folder**, for example your Documents folder. The setup is
   done once per folder, so always start the app from the same folder.
3. Start the app:
   - **Windows:** double-click `Start jigyasa_tree.py`.
   - **macOS or Linux:** open a terminal in the folder and run
     `python3 "Start jigyasa_tree.py"`.
     On macOS you can instead make the Mac start file runnable once with
     `chmod +x "Start jigyasa_tree.command"` and then double-click it (the
     first time, right-click it and choose **Open**).

The first start takes a few minutes and needs the internet. The start file:

- creates the app's own Python environment (`.venv`) inside the folder,
- installs the required packages and the Jigyasa Tree library,
- starts the app and opens it in your browser.

Later starts take a few seconds, need no internet, and the window says
"Already set up". The app opens at <http://localhost:8501> (or the next free
port, such as 8502, if 8501 is in use; the window shows the address). Keep the
black window open while you use the app, and close it to stop the app.

To try the app without your own data, open **"No file at hand? Try a sample."**
in step 1 and load the Iris (classification) or Diabetes (regression) sample.

## Manual installation

Use this instead of the start file if you prefer to manage the environment
yourself, or on a server.

```bash
# 1. Create and switch on a virtual environment
python -m venv .venv                 # on macOS/Linux: python3 -m venv .venv
.venv\Scripts\activate               # Windows
source .venv/bin/activate            # macOS / Linux

# 2. Install the Jigyasa Tree library (0.1.4)
pip install jigyasa_tree-0.1.4-py3-none-any.whl

# 3. Install the app's other requirements
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

The library can also be installed from TestPyPI instead of the included file
(the extra index is needed for numpy, pandas and the other packages):

```bash
pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ jigyasa-tree==0.1.4
```

The library is not on PyPI yet, so `pip install jigyasa_tree` does not work.

**Conda:** create a separate environment (`conda create -n jigyasa python=3.12`,
then `conda activate jigyasa`) and run steps 2 to 4 inside it.

**No internet on the target computer:** on a computer with internet and the
same operating system and Python version, run
`pip download -d wheelhouse jigyasa_tree-0.1.4-py3-none-any.whl -r requirements.txt`,
then copy the `wheelhouse` folder into the app folder on the offline computer.
The start file installs from it automatically.

## Supported data

**File formats:** CSV, XLSX and XLSM. For a workbook with several sheets, the app
asks which sheet to use. Old `.xls` files must be saved as XLSX or CSV first.

**Layout:** one row per record and one column per variable, with the column
names in the first row. Include the column you want the tree to predict.

**Classification** predicts a category, for example donor response, churn risk,
loan approval or a fraud indicator.

**Regression** predicts a number, for example revenue, collection value,
lifetime value or donation amount.

**Data rules**

- Numeric columns are used as they are.
- Text columns with up to 20 different values are converted: each value becomes
  its own 0/1 column, named like `region = North`. Text columns with more values
  (IDs, names, free text) are left out.
- Rows with blank values in the chosen columns cannot be used by the library.
  The app offers to remove them and says how many there are; alternatively,
  leave out the columns with blanks.
- With your own training and validation files, both files need the same
  columns, including the target.
- Column names such as `NO1` (NO followed by a number) are used by the library
  for its node columns; rename such columns in the data first.
- New data for scoring needs the same columns as the training data. The target
  column is not needed; if it is there (test or holdout data), it is kept
  unchanged and the app shows how well each tree predicts it.

## Evaluation and comparison

**Scores**

- Classification: accuracy, balanced accuracy, and precision, recall and F1 for
  every class, with the confusion matrix.
- Regression: R² and RMSE (the typical error).
- All scores are shown for the training rows and the validation rows. The
  validation scores show how the tree does on rows it was not built from.

**Leaf summary with lift.** For every final group (leaf): its rule, its size,
the rate of the chosen class (classification) or the mean of the target
(regression) on training and validation rows, the lift, and running totals.
Lift is the group's rate or mean divided by the overall rate or mean.

**Comparing trees.** The current tree and every saved tree are compared side by
side: training and validation scores, number of final groups, depth and number
of edits. The app names the tree with the best validation score (the simpler
one on a tie). Saved trees never change with later edits.

## Privacy and security

Jigyasa Tree Explorer is designed for use with confidential data.

- Uploaded files are kept in memory only and are gone when the browser tab is
  closed or the app stops. Nothing is saved to disk unless you download it.
- The app makes no calls to external services. Streamlit's usage statistics are
  turned off in `.streamlit/config.toml`, which also makes the app answer only
  on the computer it runs on. Keep this file in the repository.
- The only internet access is the first setup, which downloads packages from
  PyPI. No data is sent.
- **Model files (.pkl) can run code when they are opened.** The app only
  creates model files; it never opens model files uploaded by users. Only open
  model files from people you trust.
- Downloaded files (scored data, leaf summaries) contain your data; store and
  share them like the original data. Do not commit data or model files to the
  repository (`.gitignore` excludes `*.pkl`).

## Running on an internal server

By default the app only answers on the computer it runs on. To make it
available on the company network, install it with the
[manual installation](#manual-installation) and run:

```bash
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

Before doing this:

- **The app has no login.** Anyone who can reach the address can use it.
  Restrict access to the internal network or VPN, or put the app behind a
  reverse proxy that requires a company login.
- **Use HTTPS** through the reverse proxy, so data is encrypted on its way to
  the server.
- **Never expose the app to the public internet.**
- Each browser session has its own data and trees; users do not see each
  other's data, but all data in use is held in the server's memory.

## Sharing the app

Share the app as a link to this repository, or as a **clean copy** of the
folder, never the folder the app has been running from:

1. Copy the app folder.
2. In the copy, delete `.venv`, `__pycache__`, `.pytest_cache` and `wheelhouse`
   (unless it is meant for an offline installation on the same kind of
   computer). These are created when the app runs and only work on the computer
   that created them; a copied `.venv` causes the error "No Python at ...".
3. Zip the copy. A clean zip is well under 10 MB.

When uploading through the GitHub website, check afterwards that every folder
arrived, including `.streamlit` (folders whose names start with a dot can be
skipped by the upload page).

## Current limitations

- **One target at a time.** Each tree predicts one column; build a separate tree
  for each target.
- **Rebuilding needs pruning first.** A node must be pruned before it can be
  rebuilt with a different split.
- **Manual growth is limited by the original tree.** Only nodes that split in
  the original tree can be rebuilt, and a rebuild adds one split (a Jigyasa Tree
  library rule).
- **Split suggestions depend on the data, the chosen variables and the split
  settings.** A node may get few or no suggestions, for example when it holds
  few rows or the smallest group size is large.
- **Manual refinement does not necessarily improve predictive performance.**
  Pruning and rebuilding make a tree simpler or closer to business logic; check
  the validation scores after every change.
- **Processing time and memory use grow with the size of the data and the
  tree.** Drawing the tree picture takes about a second for a tree of depth 3
  and a few seconds for depth 8; Excel files are slower to read than CSV.
- The maximum depth in the app is 8, to keep the tree picture usable. Large
  trees are hard to read when shown whole; zoom in or hover over a node.
- Saved trees exist only while the browser tab is open. Download what you need
  before closing it.
- The saved model expects the converted column names (for example
  `region = North`). To use it outside the app, prepare new data the same way,
  or score it in the app.

## Troubleshooting

| Problem | Solution |
|---|---|
| "No Python at ..." | The folder contains a `.venv` copied from another computer. Delete the `.venv` folder and start again. |
| "No module named 'jigyasa_app'" | The `jigyasa_app` folder is missing; download the complete repository again. |
| The setup runs every time, or needs the internet every time | The app is started from a different folder each time (for example, the zip was extracted again). Extract it once to a permanent folder and always start it from there. |
| "Permission denied" (macOS or Linux) | Run `python3 "Start jigyasa_tree.py"`, or run `chmod +x "Start jigyasa_tree.command"` once. |
| The wrong Excel sheet was loaded | Choose the right sheet in the **Sheet** box under the upload. |
| The validation file is missing columns | With two files, the validation file needs every column of the training file, with the same kind of values. |

## Testing

With the app's environment switched on:

```bash
pip install pytest
pytest
```

All 104 automated tests should pass. They cover reading CSV and Excel files,
data preparation, training, tree editing (prune, split suggestions, rebuild,
undo, reset), the tree picture, saved trees and comparison, evaluation metrics,
lift, column and file naming, scoring, the downloads, the start file, and
click-throughs of every screen. They also rebuild trees with the Jigyasa Tree
library alone and confirm that the app's results match the library.

## Project structure

```
app.py                               the app (the five steps)
launch.py                            the one-click launcher
Start jigyasa_tree.py                start file (Windows; works on every system)
Start jigyasa_tree.command           start file for macOS and Linux
jigyasa_tree-0.1.4-py3-none-any.whl  the Jigyasa Tree library
jigyasa_app/                         the app's code
├── data_prep.py                     reading and preparing data
├── tree_ops.py                      training, pruning, rebuilding, history
├── evaluation.py                    scores, metrics, lift, comparison
├── exports.py                       rules, scored data, downloads
├── naming.py                        names of new columns and files
├── verify.py                        comparison with the library (tests)
├── viewer.py                        the tree picture component
└── tree_viewer/                     the tree picture (HTML)
assets/                              the Jigyasa Analytics logo
sample_data/                         Iris and Diabetes samples
tests/                               automated tests
.streamlit/config.toml               privacy settings
requirements.txt                     required Python packages
pyproject.toml                       test settings
.gitignore                           files never to commit
LICENSE                              Apache License 2.0
NOTICE                               copyright and trademark notice
README.md                            this file
```

## License

Copyright 2026 Jigyasa Analytics.

Jigyasa Tree Explorer is licensed under the Apache License, Version 2.0. See the
[LICENSE](LICENSE) file for the complete terms and the [NOTICE](NOTICE) file for
the copyright and trademark notice, which must be kept with any copy or
derivative work.

The Jigyasa Tree library is also licensed under the Apache License,
Version 2.0. The library file included here (0.1.4) was built before this
change, so its package information still lists the earlier MIT license until
the library is rebuilt.

## Trademarks

Jigyasa Analytics, Jigyasa Tree, Jigyasa Tree Explorer and the associated logos
are trademarks of Jigyasa Analytics.

The Apache License grants rights to use the software. It does not grant
permission to use the Jigyasa Analytics trademarks, logos or branding in a way
that suggests endorsement or affiliation.

## Third-party software

Jigyasa Tree Explorer uses these open-source packages, which are installed from
PyPI and are not included in this repository:

| Package | License |
|---|---|
| Streamlit | Apache 2.0 |
| pandas | BSD 3-Clause |
| NumPy | BSD 3-Clause |
| scikit-learn | BSD 3-Clause |
| Matplotlib | Matplotlib License (BSD-style) |
| openpyxl | MIT |

All third-party components remain subject to their own licenses.

**Sample data:** `iris_classification.csv` is Fisher's Iris data (1936), with an
invented `region` column added to show text columns. `diabetes_regression.csv`
and `diabetes_new_rows.csv` are the diabetes data of Efron, Hastie, Johnstone
and Tibshirani (2004), as distributed with scikit-learn, with a few values left
blank to show how blanks are handled.

## About Jigyasa Analytics

Jigyasa Analytics develops analytics, machine learning, artificial
intelligence, decision-support and explainable AI solutions for organisations in
financial services, publishing, subscriptions, nonprofit fundraising, textile
recycling and related industries.
