# Data and competition projects

## First run

Open **Examples → Competitions → Titanic**. In **Data**, the Training table shows the target, ID, selected features, missing and distinct values, range, mean and Pearson correlation with a numeric target. The interactive preview reads up to 501 rows. Switch to **Rows** for individual records. Use the **profile** block on a table for full counts.

Press **Run**. Terminal prints the pooled out-of-fold score and scores for each fold. Visuals has a bar chart for each model and the blend. In **Experiments**, compare runs with the same data, metric, split and seed. **Download CSV** saves the checked predictions. Files also contains `validation.csv` with row numbers, fold numbers, ground truth and held-out predictions. Only submit the predictions file.

Practice files contain synthetic data. They demonstrate file contracts and model choices. Their scores do not estimate leaderboard performance.

| Example | Input and output |
| --- | --- |
| Titanic | PassengerId and Survived, two classifiers and a probability blend |
| House Prices | Id and SalePrice with log-transformed targets and RMSLE |
| Spaceship Titanic | PassengerId and Transported, with a separate group feature used for splitting |
| Digit Recognizer | Small pixel tables, generated 1-based IDs and a reordered ImageId,Label template |
| Image labels | Binary probability for the second class from color features |
| Neural submission | A network editable in Network, one held-out fold, prediction rows and a template check in Blocks |

## Use competition files

1. Download data you are allowed to use and extract any archives. Choose **Data → Add CSV** or drop the files on Data. Inputs are shared with **Files**. Use **Open Data** in Files to inspect them.
2. Select the training table, test table and optional template. Check the inferred target, row ID and task. Column names are case-sensitive. If a column name includes a comma, use all shared features or rename the column before selecting individual features.
3. Choose features available at prediction time. The automatic selection takes shared columns and excludes the target, ID and active group or time column. Exclude target proxies, future information and any columns derived from held-out labels.
4. Choose the competition's metric and prediction type. For example, an accuracy task may require labels while a log-loss task usually requires probabilities. The binary probability column represents the second class in sorted order. Check that class in Terminal. **All classes** expects one template column per exact class name.
5. Choose **Build blocks** to inspect the program or **Run** to build and execute. Replacing a different program asks for confirmation. Use **Undo data program** before the next edit to restore the previous blocks. Save projects you want to keep before switching examples.
6. Review the template, rules, metric definition and test order before submitting. Studio checks local data and writes files. Uploads to a competition and leaderboard scoring remain on the competition platform.

With a shared ID, Eidovel rejects blank or duplicate test IDs and checks the template's IDs. Predictions are reordered to the template. With **Row order**, Eidovel generates IDs from 1. A template with the same 1…N IDs may be permuted. Otherwise template IDs are assigned in positional order, so its rows must already correspond to the test rows. A template supplies the prediction column name for single-output tasks. Without a template, a generated ID is called `Id` and the target name is used as the prediction header.

## Validation and models

| Method | When to use it |
| --- | --- |
| K-fold | Independent rows, including regression |
| Stratified | Classification with at least one example per class in each fold |
| Group | Repeated measurements, travelers in one party or other related rows. Each group stays together |
| Time series | Numeric or ISO date order. Each validation window follows its training history. Equal timestamps stay together |

Choose 2–20 folds. The earliest time window provides training history and has no out-of-fold predictions. All other methods hold out each row once. The pooled score uses all held-out predictions together. It can differ from the unweighted mean of fold scores.

Inside each fold, numeric features use the training mean, standard deviation and clipping at eight standard deviations. Missing numeric cells map to the training mean. Categories use one-hot encoding up to 32 categories and frequency encoding above that. Unknown categories map to zero. RMSLE uses log1p targets, inverts the transform on predictions and clips negative outputs to zero. Check the competition's exact scoring definition.

The browser models are linear regression or logistic classification, a 24-unit dense network, a decision tree, a 24-tree random forest, five-nearest neighbors and a linear hinge classifier. The latter uses softmax scores without probability calibration. **Blend models & seed** fits a second estimator on identical partitions and combines probabilities or regression values before taking labels. The weight applies to the first model. Each fold contributes equally to final test predictions.

For binary metrics the positive class is the second sorted label. Multiclass precision, recall, F1, IoU, Dice and ranking scores use macro averaging. IoU and Dice here apply to class decisions, including flattened pixel decisions. mAP uses average precision on class probabilities. Object detection competitions may additionally require bounding boxes, matching and specific overlap thresholds.

## Customize in Blocks

- **Tables** provides profiling, correlation, inner and left joins, Group By, filters, deduplication and arithmetic columns. **Preprocessing** includes date parts, clipping, label encoding and target means. The training table's own target mean encoder excludes the current row. Fit supervised transforms separately on each training fold.
- **Datasets → fold rows** takes a 1-based index, partition, method and seed. Use matching training and validation blocks inside a loop to train custom models on multiple splits.
- **Training → cross-validate** accepts ordinary tables and produces prediction and validation tables. Other blocks can compute, filter or export those tables.
- **Evaluate** includes scoring, blending by ID, making prediction rows from a neural network and checking them against a template. See **Neural submission** for a working program.
- **Image folder** reads a folder containing `train/<class>/<filename>` and `test/<filename>`. Supply at least two classes and enough examples for the chosen folds. Studio converts images to 8 × 8 RGB features for a quick baseline and uses test filenames as IDs. Only the derived CSVs are added to Files. Use the [image loader](image-loader.md) for higher-resolution neural training and augmentation.

## Python and Kaggle Notebook

Expand **Python & Kaggle Notebook** in Data. Download a notebook for a notebook environment or a script for local execution. The exporter uses the visible Data settings. Custom block sequences, previously trained weights, manually added transforms and external files are outside this export. The inspector's Python tab remains a reading of the block program.

For local execution, install NumPy, pandas, scikit-learn and the selected optional backend. Place the input CSVs beside the script and run it from that directory. For a Kaggle Notebook, attach the same CSVs with unique filenames under `/kaggle/input` and run the cells in order. The notebook writes the prediction and validation CSVs to `/kaggle/working`. Confirm that the competition accepts the notebook environment and output format.

**Study models** uses scikit-learn implementations. Other choices replace the first model with XGBoost, LightGBM or CatBoost. XGBoost and CatBoost also offer GPU training on compatible installations. Enable an accelerator in the environment first. Seeds keep each implementation repeatable where supported. Python estimators, fold assignments and numerical results can differ from the browser.

## Capacity and persistence

- Each CSV can use up to 128 MiB. A project can hold 100 files totaling 192 MiB. The serialized project limit is 400 MiB.
- General tables support up to 200,000 rows, 4,096 columns and 2,000,000 cells. Fully numeric CSV inputs can contain 36,000,000 cells. Wide numeric tables skip automatic snapshot duplication. A single neural tensor still has a separate limit of 4,194,304 values.
- Use Linear for wide pixel tables. Very large tree or KNN workloads can exceed browser limits. Export the study or reduce the feature set.
- Files and experiment history live in this tab. Export a project to keep blocks and files. Download earlier results from Experiments before closing the tab. A new run can replace a result with the same filename.
