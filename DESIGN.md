# Eidovel 0.8.0 — design and runtime

Eidovel is a visual language for building and inspecting neural networks with Blockly. Users connect statements in a vertical stack, step through the program and inspect how each operation changes the data. A network can branch even though its construction reads from top to bottom. Training runs locally with TensorFlow.js.

See [the example guide](README.md#choose-an-example) for starting programs and [the quick start](README.md#quick-start) for setup.

## The studio

The interface uses English labels. The left palette groups blocks under **Programming** and **Machine learning**. Search finds individual blocks. The flyout shows rendered blocks with editable defaults. Variables and Functions also offer shortcuts for the current workspace.

The workspace switches between **Blocks**, **Data** and **Network**. Data profiles CSVs from Files, selects feature and target columns, and constructs a training program with the same statements available in Blocks. Its tabular reports flow to Terminal, Visuals, Files and Experiments. In Blocks, a hat starts a program, interlocking statements specify order, and reporter blocks supply values to input slots. Separate top-level stacks define functions and components. Network shows the connections between layer blocks. Visuals expands components into their individual layers during execution. On narrow screens the inspector opens over the workspace.

| Inspector | What it shows |
| --- | --- |
| Terminal | Default tab, recent output, errors and a prompt while the program waits for a reply |
| Variables | Globals, current locals, recently changed values, collection items, tensor shapes and model summaries |
| Visuals | Training curves, evaluation results, plots, images and network structure |
| Python | Runnable scikit-learn scripts and notebooks for competition programs, plus the PyTorch-style neural preview |

**Files** in the top toolbar opens a left drawer for data previews, imports, snapshots and downloads. A file or image request opens the same drawer. A valid selection resumes execution. **Stop & close** or Escape cancels a pending request and stops the program.

### Visual language

The Epsilon mark combines the Greek letter ε with a single neuron. Use `eidovel-mark.svg` beside the live wordmark in Studio, Examples and Experiments. On phones the mark can stand alone. The tab icon in `favicon.svg` uses wider gaps and a larger dot for legibility at 16 px.

The workspace is the first screen. Keep project actions under the project name, execution controls at the right and editing tools beside the view they affect. Let the canvas expand when the user collapses either panel. At phone widths the library and inspector open over the canvas. A program waiting for input brings the terminal into view.

Use white for working surfaces, cool gray (`#F6F8FC`) for the canvas, dark ink (`#141C2C`) for text and blue (`#2455DC`) for primary actions, focus and selection. Use space and fine rules to group controls. Reserve elevation for floating menus and dialogs. IBM Plex Sans and IBM Plex Mono are bundled locally. The standard sizes are 13 px for secondary labels, 14 px for controls and body copy, and 18 px for headings. Keep keyboard focus visible, give icon buttons accessible names and respect reduced motion.

Keep the UI tokens in `apps/studio/src/styles.css`, responsive layout rules in `studio.css` and matching Blockly and chart colors in `theme.ts`. Preserve the family colors of blocks. Use `valueColors.ts` for signed weights and gradients so negative values are red, positive values are blue and zero stays neutral. Keep numerical values available alongside color. Align training plots by epoch and label each metric on its own scale.

The design follows DemoLab’s [Gemini Frontend Design](https://github.com/google-gemini/demolab/blob/main/skills/gemini-frontend-design/SKILL.md) and [Research Visuals](https://github.com/google-gemini/demolab/blob/main/skills/research-visuals/SKILL.md). When changing a view, inspect it at desktop and phone widths, including the content below the fold.

## Execution

1. **Run** starts a fresh `WorkspaceRunner` from serialized Blockly state. It enters the first `when ▶ clicked` stack. The generator-based evaluator can suspend a statement or an expression, including a nested function call.
2. **Step** pauses before the first statement. Advancing executes the highlighted statement and pauses at the next statement. Loops yield to the browser. Training is one statement with progress and pause checks between epochs.
3. **Ask** emits the requested type, prompt and block ID. The host opens Terminal and returns a promise. Invalid input keeps the prompt active. A valid reply assigns the value once and resumes the same run. Changing tabs preserves a terminal draft.
4. **Read** and image requests also suspend execution. The browser owns file choice, camera access and downloads. Core receives a value or a cancellation.
5. **Stop** cancels a pending request and unblocks a paused run. Errors carry a message and, where available, a source block and hint. The host flushes the last variable preview and disposes the runner's model resources on exit.

Terminal keeps up to 400 lines. Variables samples updates to avoid rendering on every loop iteration. Its previews bound depth and item counts and handle shared or cyclic collections. An unknown model dimension appears as `?` until enough shape information is available.

The Python panel translates the active stack. For competition workflows, `competitionPython.ts` emits a complete script with pandas and scikit-learn. The inspector disables downloads if a step cannot be translated. The neural preview uses helper calls for image transforms, graph composition and training callbacks. The interpreter evaluates blocks directly. The competition worker runs predefined Python routines with tables as input values and shares estimator, pipeline and split definitions with the exporter.

## Values and positions

- Scalars include finite numbers, booleans, text and null. Terminal accepts text, safe integers, decimal or exponential numbers, boolean replies and lists. Lists can use spaces, commas or JSON array syntax.
- Lists preserve order. Dictionaries use string keys. Collections passed into functions share their underlying values, so mutations remain visible to the caller.
- Functions accept up to 16 positional arguments. Calls can nest 100 levels. A function reads local variables first, then globals. Assignments within a call stay local. Falling through a definition returns null.
- Control flow covers conditions, loops, inclusive ranges with signed steps, collection iteration, break and continue. Iterating over a collection uses a snapshot of the iteration order.

| Operation | Convention |
| --- | --- |
| Text and list positions | Start at 1, inclusive slice end |
| Layer and prediction output selectors | Start at 1 |
| Epoch numbers | Start at 1 |
| Tensor axes, tensor coordinates and batch image positions | Start at 0, negative values count from the end, slice end excluded |
| Class IDs | Start at 0 in the dataset's class order |

A Eidovel tensor stores its shape and a flat `Float32Array` or `Int32Array`. The shape determines how the same values form rows, sequences or images. An individual tensor can have up to 16 dimensions and 4,194,304 values. Reshape preserves the element count and can infer one dimension from `-1`.

Elementwise arithmetic broadcasts from the trailing axes. Matrix multiplication contracts the last matrix dimensions and broadcasts leading batches. Reductions accept a chosen axis or all values. Concat extends an existing axis. Stack inserts one.

## Data preparation

**Tables.** CSV accepts comma, semicolon or tab separators and quoted fields. Headers must be distinct. JSON arrays and objects become lists and dictionaries. TXT produces text. A general table holds up to 200,000 rows, 4,096 columns and 2,000,000 cells. Fully numeric CSV inputs can contain up to 36,000,000 cells. Large numeric source tables stay in Files and skip duplicate automatic snapshots. Preserve the selected column order when preparing new examples.

**Competitions.** The expandable group in Blocks includes data selection, feature engineering, validation, estimators, fitting, prediction, scoring, blending and submissions. Data generates assignments using the same blocks. A fit without a validation plan uses all rows. With folds, each pipeline learns its preprocessing from the training partition and contributes equally to test predictions. Studio runs scikit-learn in a dedicated Pyodide worker. Stop can terminate an in-flight fit. The headless core has a lightweight CPU implementation for environments without a Python host. The [competition guide](docs/competitions.md) describes the scope and supported file layouts.

**Preprocessing.** Drop incomplete rows, fill missing values with a constant or column mean, one-hot encode categories, standardize by population standard deviation or scale by the observed range. Use the training table as `fit on` for validation and test transformations. Unknown categories then produce zeroes in the training table's indicator columns.

**Datasets.** A dataset carries feature rows, labels, feature names and class names. An optional `sampleShape` restores each flat row to a higher-dimensional sample. The leading batch axis counts examples. Classification maps labels to class IDs. Regression keeps numeric targets and an empty class list. A two-way split stratifies classification and shuffles regression rows. A three-way split reserves separate validation and test rows and keeps a training example from each class.

Iris, XOR, Spiral and Blobs cover small tabular tasks. Digits contains 800 grayscale samples of shape `[8, 8, 1]`, adapted from the [UCI Optical Digits training data](https://doi.org/10.24432/C50P49) by E. Alpaydin and C. Kaynak (1998) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Selection and encoding notes](packages/core/src/data/DIGITS.md) describe the subset and its separate split.

### Images

The image picker accepts PNG and JPEG. A single image is scaled down to at most 1,024 pixels on its longest side. For a dataset, students add named groups of files or select a parent folder of labeled subfolders. Each of at least two distinct classes needs one or more images. The picker resizes samples to a common RGB shape and normalizes their pixels to 0–1. Each sample has at most 65,536 values. The whole batch must fit the tensor limit.

**Start camera** requests video only, following an explicit action in a secure browser context. **Take photo** returns one frame. The picker stops the stream after capture, cancellation, page hiding or unmount. If a permission request finishes after cancellation, the arriving tracks are immediately released.

Image operations use `[height, width, channels]` or `[batch, height, width, channels]`. A single image can be wrapped in a batch for prediction or selected from a batch for inspection. Resize, grayscale and normalization prepare pixels. Random rotation, flip, crop with resize, brightness changes and noise are sampled each time the blocks run. Apply augmentation only to training data.

### Sequences

The text blocks tokenize training examples and assign vocabulary IDs. Padding uses `0`, unknown words use `1` and learned words start at `2`. Encoding truncates long sequences and pads short ones on the right. Reuse the vocabulary and sequence length at inference time.

Embedding maps IDs to vectors. RNN, LSTM and GRU accept samples shaped `[steps, features]` and return either the last result or all steps. Recurrent inputs are capped at 1,024 steps. Positional encoding adds sinusoidal features. Attention, SelfAttention, MultiHeadAttention and LayerNorm operate on sequence features. For multiple heads the feature width must divide evenly among heads. Separate keys and values need equal sequence lengths. The attention score budget is 1,000,000 entries per sample across all heads.

## Network editing

The applied Blockly workspace is the program saved to disk. Network reads a bounded snapshot of declarations and edits a local draft. Shape inference uses known data, literals and model definitions without executing functions, file reads, input or training. The same check feeds the diagram and the badges drawn beside Blockly statements.

Apply validates the draft and checks the original declaration against the current blocks. It replaces a contiguous set of model statements in a copy of the workspace. A simple chain can become Sequential. Branching models get named connections in dependency order. The model variable and downstream training statements remain connected. If another stack uses those connections or a loop determines the topology, the source stays in Blocks. An observed network is a read-only record of one execution with links back to available block IDs.

Components expand into layer groups. Independent uses own their parameters. Shared uses refer to the same trainable tensors and accumulate contributions from all paths. Shape and parameter accounting follow the same grouping. Formula blocks describe bounded expression trees for activations, numeric losses and optimizer steps. The custom optimizer computes state before weights. A pending gradient is scoped to the current run.

### Visual modules and source identity

A module declaration owns a set of local assignments and a return expression. Each invocation gets its own variable frame. The runtime binds named input positions, size and numeric settings, then expands only the graph reachable from its results. Expansion preserves source IDs and reuses a single parameter set for each shared group. Recursive calls are rejected. At most 24 definitions may be active at once. Scans are bounded by 256 steps and the expanded graph limit. A repeat builds depth, while a scan slices a time axis and carries state. Optional layer-step metadata supports navigation after model and history imports.

The editor derives a temporary graph from a definition using formal inputs. A subgraph selection becomes one call and any needed output selectors. The underlying Blockly data fields retain the layout and sample shapes. Static checks use literals and never execute a drawing, file picker or training program. For dynamic declarations, an editable snapshot is constructed only when the actual layer types and weight ownership can be represented safely. Legacy projects can omit all new metadata.

Parameter, broadcast, matrix, axis, reduction and masking layers use the same shape contracts in static inspection, TensorFlow.js and model loading. Parameters are explicitly initialized. Their input anchor contributes shape and batch size without a gradient. Shared slots collect gradients from every use. Numeric tests compare a scanned module against a recurrent layer and finite differences.

## Inspecting a run

The interpreter publishes borrowed models after initialization, after completed epochs and at manual optimizer boundaries. The recorder copies layer variables in the same order used by model files, storing each shared parameter once. It keeps bounded CPU arrays and sample rows. The run can then release its native model. A callback associates the matching portable checkpoint with the final frame, including an earlier restored best epoch.

The workspace chooses a frame and a sample independently. A temporary model evaluates a read-only forward pass and derivatives in inference mode. A label selects the sample loss. A chosen output unit selects the corresponding predicted value. Attention and recurrent displays derive their coefficients and intermediate states from the same weights and inputs. Neuron bundles and tensor tiles retain an index into the underlying data so a click edits an actual scalar.

An edit replaces one tensor array in a draft. Saving creates a new file without overwriting the source checkpoint. The mask for a frozen neuron includes its incoming kernel column and bias. A fit applies the mask on every mini-batch and restores the selected values after optimizer updates. Manual steps respect the same mask. Replay files carry a single checkpoint, the other weight frames and optional samples. Their parser checks the data and allocation limits before exposing a trace to the studio.

## Building models

**Sequential.** A Sequential reporter collects layers in order. A program can also create a model and append layers. Dense applies an affine transformation. Activation blocks are separate layers. Older combined Dense blocks retain their historical automatic output sizing. BatchNorm, Dropout, Flatten and Reshape work alongside the learned layers. Conv1D and Conv2D use channels last, with configurable filters, kernel, stride and padding. Max, average and global average pooling reduce spatial or sequence dimensions.

**Functional.** An Input represents one sample, excluding the batch dimension. Saving a node in a variable allows two paths to start from the same value. Applying a layer returns another node. Add, subtract, multiply and average require identical shapes. Concat uses a sample axis, with `-1` denoting the last, and requires all other dimensions to match. Attention can take separate query, key and value branches.

A model connects original inputs to final outputs. Use a pair or list for multiple connections. Keep that order for input tensors, targets and per-output losses. All batches must agree on sample count. Each input has one to five dimensions and up to 65,536 values. A graph supports up to 64 inputs, 64 outputs and 256 layers. Shape and parameter checks run before large allocations.

**Compile.** Adam, AdamW, SGD and RMSprop take a learning rate. For multiclass classification use one logit per class or explicit Softmax with CrossEntropy and integer labels. BinaryCrossEntropy uses a single logit or Sigmoid. Logit-based predictions convert to probabilities once. Scalar regression uses a single numeric output and MSE, MAE or Huber. See [the output and loss guide](README.md#build-a-network).

## Training and evaluation

**Train** starts a fresh fit. **Resume** uses an existing model, its optimizer and saved epoch. Each call accepts up to 2,000 additional epochs, with a history limit of 100,000. TensorFlow.js prefers hardware WebGL and falls back to CPU if WebGL is unavailable or the browser reports a software renderer such as SwiftShader. The desktop status bar shows the active backend. Small batches and networks keep experiments responsive, especially on CPU.

| Setting | Effect |
| --- | --- |
| Validation | Reserve a fraction of the training rows or supply a separate holdout. The latest setting replaces the previous one. |
| Early stopping | Count epochs without the required decrease in loss or increase in accuracy. Optionally restore the best weights. |
| Save best | Update a model checkpoint in Files when its own monitored metric improves. |
| Schedule | Choose one of StepLR, ExponentialLR, CosineAnnealingLR or ReduceLROnPlateau. |
| Reset | Clear the training options on that model. |

Validation metrics require held-out data. Accuracy monitoring requires a single classification output. The report retains loss, learning rate and available accuracy and validation metrics for each completed epoch. Restoring weights leaves that history intact. The best epoch follows the early stopping metric, then the checkpoint metric, then validation loss or training loss if no monitor was set.

Reserve test data for the final evaluation. Inspect probabilities, accuracy and confusion counts for any classification output. Use numeric predictions and regression losses for scalar targets or tensors matching the output of a functional model. Training, validation and evaluation use the sum of the per-output losses. Trained models expose layer outputs and available parameters, including weights, biases and normalization statistics.

### Structured losses and checkpoints

For class scores the final axis is the class axis. Cross-entropy uses one target per position. The objective divides by active positions and excludes ignored labels from metrics. Output coefficients, frozen coordinates and shared-variable ownership are evaluated before applying optimizer updates. Gradient accumulation flushes the last partial group. Transferring parameters by source, slot and coordinates creates a new training history and clears optimizer moments. Previewing a comparison leaves both models intact.

## Visuals

The gallery holds up to 24 figures per run. Named series can share a line plot, and a loop can append points to a running trace. Charts support titles, axis labels, colors, legends and grids where appropriate. List and grid views, full-screen display and PNG export help compare experiments. The architecture view links layers to their source blocks.

| Figure | Display limit |
| --- | --- |
| Live line | Latest 4,096 points per trace |
| Histogram | 1–128 bins |
| Bars | 256 bars |
| Matrix or heatmap | 1,024 rows or columns and 262,144 cells |
| Image | 4,096 pixels per side and 1,048,576 pixels overall |

## Persistence and file boundaries

New files use the Eidovel name. Readers also accept the previous Gradflow format tags and file extensions. When restoring a workspace, module or saved block, convert only the old Blockly type prefix. Leave user text, IDs, filenames and program data intact. For each browser library, use the older storage key only if the Eidovel key is absent. Writes go to the Eidovel key. Keep the existing file versions and validation rules.

- **Project.** The current name and Blockly state are autosaved in `eidovel:project:v1`. A version 1 `.eidovel.json` export contains the program and variable definitions. Version 2 also includes the entire file library. The project parser validates filenames, sizes and duplicates before replacing the library. The project file limit is 400 MiB including escaped text. Terminal history and original picker images are temporary.
- **Files.** A browser tab keeps up to 100 files and 192 MiB in memory. Individual CSVs are capped at 128 MiB, JSON and TXT files at 8 MiB and model or weight files at 32 MiB. Upload or drop a file, inspect it and add a read block. Program exports and checkpoints appear as downloadable results. Refreshing or closing the tab clears temporary files.
- **Snapshots.** Before disposing a runner, the host serializes trained models and global dictionaries, tables and reports. The library stores these as model files, JSON and CSV. Reuse a vocabulary or fitted table through a named read block. Export includes snapshots and all other files from the current tab.
- **Models.** A `.eidovel.model.json` file includes the architecture, compile settings, shapes, available labels and learned values. A `.eidovel.weights.json` file needs a matching compiled architecture. Extended version 2 supports branch connections, advanced layers and higher-rank inputs. The loader validates topology, shapes and finite weight data.
- **Continuation.** Fitted model files carry `trainingState` with the epoch represented by their weights, metric history, optimizer iteration and moments, schedule, early stopping options and any validation fraction. Explicit validation tensors and checkpoint destinations are supplied by the program. Resume appends to history through the saved epoch. Restoring the best epoch restores its optimizer state as well. Loading legacy models and standalone weights preserves inference support.

## Implementation map

| Location | Responsibility |
| --- | --- |
| [Core](packages/core/src) | `ir.ts` defines values and errors. `interpreter.ts` runs blocks. `language.ts` and `input.ts` implement language and reply semantics. |
| Data modules | `tensorOps.ts`, `table.ts`, `dataFiles.ts`, `datasets.ts`, `images.ts` and `imageOps.ts` implement local data operations. |
| Network editor | `blueprint.ts`, `networkCheck.ts`, `auto.ts` and `networkEdit.ts` read, check and rewrite declarations. `NetworkEditor.tsx`, `NetworkCanvas.tsx` and `ShapeBadges.tsx` present the model. |
| Reuse and training | `components.ts`, `formula.ts`, `manual.ts`, `sequenceBatch.ts` and `optimizerState.ts` implement reusable layers, custom operations, masks and saved optimizer state. |
| Network inspection | `timeline.ts`, `timelineArchive.ts`, `probe.ts` and `freeze.ts` handle snapshots, replay, derivatives and frozen values. `NetworkWorkbench.tsx` and `TraceLab.tsx` coordinate the views. `NeuronMap.tsx`, `edgeRenderer.ts`, `LayerLens.tsx` and `ParameterGrid.tsx` render connections and tensor details. |
| Network modules | `graph.ts`, `advancedLayers.ts`, `network.ts`, `nativeNetwork.ts`, `engine.ts` and `training.ts` validate and execute models. `modelFile.ts` handles persistence. |
| [Studio](apps/studio/src) | `App.tsx` owns run state and host callbacks. `Workspace.tsx`, `toolbox.ts` and `spawn.ts` manage Blockly. `Panel.tsx` and tab components display results. |
| [Tests](packages/core/test) | Vitest exercises the core on CPU. Workspace examples cover complete programs. |

When adding an operation, keep its Blockly definition, defaults, category and search terms together with the runtime behavior, errors and Python preview. Test a valid example and a failing boundary case. Verify that Stop releases any new asynchronous request.
