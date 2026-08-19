# Loan Safety Classification: Decision Trees & a From-Scratch Random Forest

Predicting loan safety (safe vs. risky) from LendingClub loan data using
decision trees of varying depth, a `GridSearchCV` hyperparameter search,
and — the centerpiece of this project — a **random forest classifier
implemented from scratch** (bootstrap aggregating + majority-vote, not a
call to `sklearn.ensemble.RandomForestClassifier`).

Built from coursework for **CSE 416 (Introduction to Machine Learning)**,
University of Washington. See [Results](#results) for the actual numbers
this notebook produced, including a hyperparameter-search result that
turned out more interesting (and more honestly reported) than a clean
textbook answer.

> **⚠️ This notebook will not run out of the box, for two separate
> reasons.** (1) It depends on `lending-club-data.csv`, a course-provided
> dataset not included in this repo (not redistributed — see Known
> Limitations) — cloning and running immediately will fail on the first
> data-loading cell with `FileNotFoundError`. (2) The tree-visualization
> code needs the **Graphviz system binary** installed separately from the
> `graphviz` Python package — see Known Limitations.

## What this does

1. Explores the loan dataset directly (`mode_grade`, `percent_rent`) before
   modeling, and confirms the class imbalance in the target.
2. Trains decision trees at depth 6 and depth 10 to directly observe
   overfitting as tree depth increases.
3. Runs a `GridSearchCV` search over `max_depth` and `min_samples_leaf` to
   find the validation-accuracy-maximizing combination.
4. Implements **`RandomForest416`**, a random forest classifier built from
   scratch: bootstrap-samples the training data per tree
   (`np.random.randint`-based resampling with replacement) and aggregates
   individual tree predictions by majority vote (`scipy.stats.mode`).
5. Compares the from-scratch random forest against the single decision
   trees across the same depth range.

## Results

- Class balance: **7,606 safe loans (84.51%)** vs. **1,394 risky loans
  (15.49%)** — a real, meaningfully imbalanced classification problem.
- `mode_grade = 'B'`, `percent_rent = 0.483` (dataset exploration answers).
- Depth-6 tree: **85.9% train / 83.4% validation** accuracy.
- Depth-10 tree: **88.4% train / 81.5% validation** accuracy — a clear,
  directly observed overfitting signal (higher train accuracy, lower
  validation accuracy, as depth increases).
- `GridSearchCV` best parameters: **`max_depth=1, min_samples_leaf=1`**.
  This is a real, run result, reported honestly rather than smoothed over
  — given the ~85%/15% class imbalance, a depth-1 tree can score
  deceptively well by leaning on the majority class, which is exactly the
  kind of result that motivates looking past accuracy alone (precision/
  recall, or a cost-sensitive metric) for imbalanced classification. It's
  included here as a genuine finding, not edited into a cleaner-looking
  number.
- `RandomForest416` (2 trees, depth 1): **84.7% train / 83.7% validation**
  accuracy — competitive with the single depth-6 tree despite much shallower
  individual trees, illustrating the variance-reduction benefit of
  bootstrap aggregation.
- A 3D wireframe plot of validation accuracy across the
  `(max_depth, min_samples_leaf)` grid, and a depth-vs-accuracy comparison
  plot (single tree vs. `RandomForest416`), are both saved as outputs in
  the notebook.

## What's original vs. course-provided

The course notebook provided data loading and basic setup. Written for
this assignment: the dataset-exploration answers, training and evaluating
both fixed-depth trees, the `GridSearchCV` configuration and its result
interpretation, and — the most substantial piece — the entire
`RandomForest416` class (bootstrap sampling logic and majority-vote
aggregation implemented from first principles).

## Known limitations

- **Data not included.** The notebook loads `lending-club-data.csv` (in
  the spirit of the LendingClub loan-safety dataset used in the Coursera
  Machine Learning Specialization); the raw file isn't available to
  include here. To rerun, supply a matching CSV with loan grade, payment
  history, and safety-label columns in the same directory.
- **Tree visualization needs a system-level Graphviz install, not just the
  Python package.** `draw_tree()` calls `sklearn.tree.export_graphviz`
  and renders it via the `graphviz` Python package, which is a thin
  wrapper around the `dot` command-line tool. `pip install graphviz` alone
  is not enough — the Graphviz binary itself must be installed separately
  (e.g. `apt install graphviz` on Linux, `brew install graphviz` on macOS,
  or the installer from graphviz.org / `choco install graphviz` on
  Windows, with `dot` on your `PATH`), or the visualization cells will
  fail with `ExecutableNotFound` even though the notebook imports cleanly.
- The `GridSearchCV` result above (`max_depth=1`) is a legitimate but
  somewhat degenerate optimum given class imbalance — see the note in
  Results. It's reported as-is rather than re-tuned after the fact.

## Running this code

```
pip install -r requirements.txt
```

You'll also need the Graphviz system binary installed separately (see
Known Limitations above) for the tree-visualization cells to work. Then
supply `lending-club-data.csv` in the same directory, open
`loan_safety_decision_trees_random_forest.ipynb` in Jupyter, and run all
cells top to bottom. Dependency versions in `requirements.txt` are
unpinned — the exact versions originally used weren't captured, so this
lists package names only, not a locked environment.
