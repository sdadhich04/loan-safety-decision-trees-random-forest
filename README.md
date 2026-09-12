# Loan Safety: Decision Trees and Random Forest

This repository contains a Python/Jupyter notebook for classifying loans as
safe or risky from LendingClub loan data. It is coursework from CSE 416
(Introduction to Machine Learning) at the University of Washington.

## What it does

The notebook:

- explores the loan data and converts categorical features with one-hot encoding;
- trains decision trees at selected depths and evaluates train/validation accuracy;
- searches decision-tree hyperparameters with `GridSearchCV`;
- implements `RandomForest416`, which trains bootstrapped decision trees and
  combines their predictions by majority vote; and
- plots accuracy comparisons across tree depths.

## Tools, libraries, and hardware

- Python and Jupyter Notebook/JupyterLab
- `pandas`, `numpy`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`, and
  the Python `graphviz` package
- No hardware-specific code or hardware requirement is specified.

## Running the notebook

1. Install the Python dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

2. Place a compatible `lending-club-data.csv` in the repository directory.
   The dataset is not included here.
3. Open `loan_safety_decision_trees_random_forest.ipynb` in Jupyter and run
   the cells from top to bottom.

The tree-visualization cell also requires the Graphviz system executable
(`dot`) to be installed and available on `PATH`.

## Credits

Sparsh Dadhich is the repository author and the sole author shown in the Git
commit history. The coursework context is CSE 416 at the University of
Washington.
