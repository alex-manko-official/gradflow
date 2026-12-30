# Data and competition projects

## First run

Open **Examples → Competitions → Titanic**. In **Data**, the Training table shows the target, ID, selected features, missing and distinct values, range, mean and Pearson correlation with a numeric target. The interactive preview reads up to 501 rows. Switch to **Rows** for individual records. Use the **profile** block on a table for full counts.

Press **Run**. Terminal prints the pooled out-of-fold score and scores for each fold. Visuals has a bar chart for each model and the blend. In **Experiments**, compare runs with the same data, metric, split and seed. **Download CSV** saves the checked predictions. Files also contains `validation.csv` with row numbers, fold numbers, ground truth and held-out predictions. Only submit the predictions file.

Practice files contain synthetic data. They demonstrate file contracts and model choices. Their scores do not estimate leaderboard performance.

| Example | Input and output |
| --- | --- |
| Titanic | PassengerId and Survived, two classifiers and a probability blend |
| House Prices | Id and SalePrice with log-transformed targets and RMSLE |
| Customer groups | Group 36 synthetic customers by order count and average basket size using K-means, with no known labels |
| Spaceship Titanic | PassengerId and Transported, with a separate group feature used for splitting |
| Digit Recognizer | Small pixel tables, generated 1-based IDs and a reordered ImageId,Label template |
| Image labels | Binary probability for the second class from color features |
| Neural submission | A network editable in Network, one held-out fold, prediction rows and a template check in Blocks |

## Choose a learning task

The task block describes what the model should learn from a table. **Fit** trains the model. You can connect the task directly to Fit or pass it through **Features** to select columns and exclude an ID.

| Task | What the model learns | Example |
| --- | --- | --- |
| Classification | Predict a category from a labeled column | Did the passenger survive? |
| Regression | Predict a number from a labeled column | What is the sale price? |
| Clustering | Group rows with similar features, without a target column | Which customers have similar ordering patterns? |

Open **Data → Clustering** or **Examples → Competitions → Customer groups** and press **Run**. Visuals shows the number of rows in each group. The result file pairs each customer ID with a cluster number. These numbers identify groups and have no ranking.

For your own data, a single training CSV is enough for clustering. Choose **Clustering** in Data, check the feature columns and row ID, and select the number of clusters. By default, the result covers the training rows. Adding a separate test table assigns its rows to the learned clusters. In Blocks, connect the K-means estimator to Fit, leave validation empty and choose **Labels** on Predict. Supervised metrics and prediction blending require a different task.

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

Studio loads Python and scikit-learn into a local worker on the first fit. You can continue to use the editor while Python loads. **Stop** cancels a fit. The worker clears its models after each run and can reuse the Python runtime for the next run.

For each fold, a scikit-learn pipeline learns preprocessing on that fold's training rows. Choose mean, median or zero for missing numeric values and standard, min-max or no scaling. One-hot encoding handles unseen categories with zeros and groups infrequent categories above 64 categories per column. Ordinal encoding uses −1 for unknown categories. For regression, **Target scale** switches between the original numbers and log(1 + y). Choosing RMSLE in Data suggests the log scale. You can change it independently. With log scaling, the model learns from nonnegative targets and converts predictions back to the original units. Older log regression blocks load with that scale selected.

| Estimator block | scikit-learn classes | Editable settings |
| --- | --- | --- |
| K-means | KMeans for clustering | Number of clusters, seed |
| Random forest | RandomForestClassifier, RandomForestRegressor | Trees, maximum depth |
| Decision tree | DecisionTreeClassifier, DecisionTreeRegressor | Maximum depth |
| Linear | LogisticRegression, Ridge | C or alpha |
| Linear SGD | SGDClassifier with log loss, SGDRegressor | Epochs |
| Nearest neighbors | KNeighborsClassifier, KNeighborsRegressor | Neighbor count |
| Linear SVM | SVC with a linear kernel and probability estimation | C, classification only |
| Dense MLP | MLPClassifier, MLPRegressor | Hidden units, maximum iterations |

If the optimizer reaches its limit, Terminal shows a convergence warning. Increase the MLP iteration limit or adjust preprocessing and compare validation scores.

**Blend models & seed** fits a second estimator on identical partitions and combines probabilities or regression values before taking labels. The weight applies to the first model. Each fold contributes equally to final test predictions.

For binary metrics the positive class is the second sorted label. Multiclass precision, recall, F1, IoU, Dice and ranking scores use macro averaging. IoU and Dice here apply to class decisions, including flattened pixel decisions. mAP uses average precision on class probabilities. Object detection competitions may additionally require bounding boxes, matching and specific overlap thresholds.

## Customize in Blocks

Open **Blocks** and expand **Competitions** at the top of the left panel. To see the pieces already connected, load Titanic in Data and choose **View blocks**. For a new stack, connect file reads and assignments under the start block. Store a value with **set** and use its variable wherever you need that result again.

1. **Data & task** reads a CSV, defines the learning task and selects columns. Connect the optional test table to restrict automatic feature selection to shared columns. You can train with only a training table.
2. **Feature engineering** includes filters, joins, grouping, calculations, clipping and encoding. Use the preprocessing block on **Fit** for transformations that should learn inside each fold. Apply manual target encoding only after splitting. Excluding the current row alone cannot prevent other validation labels from leaking.
3. **Validation** creates a reusable split plan. **Fold rows** selects the training or validation portion by 1-based fold number for custom workflows. **Held-out rows** returns predictions from the folds of a fitted model.
4. **Estimators** offers a separate block for each model in the table above. Save an estimator in a variable or plug it into **Fit**.
5. **Fit & predict** trains an estimator using a task or feature selection. Leave validation empty for a full-data fit. Save the fitted model and connect it to several predictions on different tables. Choose labels, binary probability, class probabilities or regression values for each prediction.
6. **Scoring & blends** lets you attach several **Evaluate** statements to the same validated model. To blend fitted models, use a common training table, target and folds. Connect blends together for more than two models. The separate table blend matches rows by ID.
7. **Submissions** aligns a prediction table to a sample and checks IDs. **Export** writes the table to Files. Omit both steps to inspect results in Variables or continue transforming the table.

After a custom edit, **Data** lets you inspect inputs and results. **Run** still executes your connected program. Choose **New setup** to prepare a replacement and **Reset** to discard that draft. Older standard Data programs open as editable steps. An older validation block in a hand-built program stays in place to preserve the rest of the stack.

## Image inputs

- **Neural submission** demonstrates a trainable network, a held-out partition, prediction rows and a template check.

- **Image folder** reads a folder containing `train/<class>/<filename>` and `test/<filename>`. Supply at least two classes and enough examples for the chosen folds. Studio converts images to 8 × 8 RGB features for a quick baseline and uses test filenames as IDs. Only the derived CSVs are added to Files. Use the [image loader](image-loader.md) for higher-resolution neural training and augmentation.

## Python and Kaggle Notebook

Open **Python** in the right inspector. The program starts at `main()`. Use **Imports**, **Program**, **Estimator**, **Fit** and **Predict** to inspect the code. **Copy**, **.py** and **.ipynb** include all the definitions needed by the connected steps. The compiler follows the actual assignments, models, predictions and file writes, including supported manual table operations. A disconnected required input or unsupported step explains what prevents export. Custom neural networks retain the educational PyTorch preview.

For local execution, install NumPy, pandas, scikit-learn and the selected optional backend. Place the input CSVs beside the script and run it from that directory. For a Kaggle Notebook, attach the same CSVs with unique filenames under `/kaggle/input` and run the cells in order. The default program writes the prediction and validation CSVs to `/kaggle/working`. Confirm that the competition accepts the notebook environment and output format.

In Data, **Python & Kaggle Notebook → Study models** exports the same scikit-learn workflow. Optional export choices replace the first estimator with XGBoost, LightGBM or CatBoost. XGBoost and CatBoost also offer GPU training on compatible installations. Enable an accelerator in the environment first. Results can vary with package versions, numerical precision and the selected backend. Only output files connected in the program are written.

## Capacity and persistence

- Each CSV can use up to 128 MiB. A project can hold 100 files totaling 192 MiB. The serialized project limit is 400 MiB.
- General tables support up to 200,000 rows, 4,096 columns and 2,000,000 cells. Fully numeric CSV inputs can contain 36,000,000 cells. Wide numeric tables skip automatic snapshot duplication. A single neural tensor still has a separate limit of 4,194,304 values.
- Try Linear SGD for wide pixel tables. Very large tree or KNN workloads can exceed browser limits. Export the study or reduce the feature set.
- Files and experiment history live in this tab. Export a project to keep blocks and files. Download earlier results from Experiments before closing the tab. A new run can replace a result with the same filename.
