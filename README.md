# <img src="apps/studio/public/eidovel-mark.svg" alt="" width="32" height="32" align="middle"> Eidovel

Build, train and inspect neural networks in your browser without writing code. Start with **Data** to explore a dataset, compare models and prepare a competition submission. Open **Blocks** to customize the program or **Network** to inspect and edit a neural architecture.

The name **Eidovel** draws on the Greek *eidos*, meaning “form” or “image”. The goal is to make the structure and behavior of a complex neural network visible and understandable.

Visual neural networks run locally with TensorFlow.js. Competition blocks train with scikit-learn in a local Python worker. You can export the connected program as a Python script or Jupyter notebook. The browser uses WebGL when available and falls back to the CPU. No API key or training server is required.

## Quick start

Install Node.js 20+ and npm. From the repository root, run

```sh
npm ci
npm run dev
```

Open [the studio](http://localhost:5173). Vite requires port 5173 to be free.

The first development start or build needs network access to download the Python packages pinned by Pyodide. Studio verifies their checksums and caches them in `apps/studio/public/sklearn/`. The built site serves these files locally. The first competition fit loads Python, pandas and scikit-learn in the browser. No system Python installation is needed.

**Export your current project before loading an example.** Eidovel autosaves one workspace in browser storage. Loading another project replaces it. Click the project name beside the Eidovel logo and choose **Export project** or **Import project** to move a `.eidovel.json` project between browsers. Export includes the program, variable definitions and **all files in the current tab**, including training snapshots. Review **Files** in the top toolbar before sharing a project. Remove any private data, including files left by earlier examples.

**Moving from Gradflow?** Open an existing `.gradflow.json` file with **Import project**. Eidovel also reads older models, weights, modules, blocks and training histories. In the same browser at the same address, Studio can read the previous autosave, personal libraries and image settings. New project exports use `.eidovel.json`.

### Choose an example

Open the [Examples gallery](http://localhost:5173/#examples) from the Studio toolbar. Search by name or description, filter by topic or sort by name or block count. The previews illustrate each program without running it. Press **Esc** or choose **Back to Studio** to return to your workspace unchanged.

Select a card to load its program, then press **Run**. Use **Step** to follow a value through the blocks.

| Example | What to try |
| --- | --- |
| **Number list** | Enter `3 4 5` in Terminal. Step into `summarize` and watch `total` in Variables. The result is `{"count": 3, "sum": 12}`. |
| **Ask XOR** | Enter `0` and `1` separately. The expected class is `1`. Answer `yes` for another pair or `no` to finish. |
| **XOR**, **Iris**, **Linear regression** | Compare nonlinear classification, a held-out test set and a scalar prediction for `y = 2x + 1`. |
| **Tensor math** | Compare matrix shapes and download a product from Files. |
| **CSV workshop** | Open the sample table and trace a missing value through imputation, standardization and one-hot encoding. |
| **Save & reload** | Compare predictions before and after a model round trip. Download the model from Files. |
| **Resume training** | Save at epoch 4, load the checkpoint and train for 6 more epochs. Inspect all 10 epochs in Visuals. |
| **Digits CNN** | Train on handwritten digits. Compare a test image with its expected label and the model's probabilities. |
| **Image Classifier** | Label your photos, train a network and classify a new picture. |
| **Time Series** | Forecast the next point in a repeating wave with an LSTM. |
| **Text Classification** | Inspect the vocabulary built from short reviews and try a new phrase with the GRU. |
| **Attention Demo** | Compare two reversed token sequences with and without positional encoding. |
| **Encoder–decoder** | Ask for the first or second bit in a pair. Follow the query, keys and values through cross-attention in Visuals. |
| **Live curves**, **Plot gallery** | Add points to two lines while a loop runs. Compare multiple views of a dataset side by side. |
| **Residual network**, **Two inputs · two outputs** | Trace a shortcut connection. Predict a sum and an XOR result with one loss per output. |
| **Inside the network** | Inspect the weights and intermediate outputs of a trained model. |
| **Overfitting**, **Learning rate** | Track validation loss and save the best model. Compare a cosine schedule with the loss curve. |
| **Reusable layers**, **Shared encoder** | Change a component's width, then compare independent copies with two branches that reuse one set of parameters. |
| **Dynamic network** | Enter a depth in Terminal and inspect the resulting layers in Network. Run again with a different depth. |
| **Manual training** | Follow a differentiable activation, a numeric loss and a custom momentum update through a loop. |
| **Masked attention** | Compare batches with different sequence lengths and see which positions the mask excludes. |
| **Set weights by hand** | Initialize a single neuron, set its weights to 1 and −1 and its bias to 0. Test subtraction without any training. |
| **Dense from scratch** | Follow two named parameters through matrix multiplication and addition. Change a single weight and compare the predictions. |
| **Custom Attention** | Inspect projections, scores, scaling, masking and the final weighted sum. |
| **Residual Module** | Open the Residual definition. Set strength to 0 for an identity mapping or enable Repeat to compare weight sharing. |
| **Custom RNN** | Inspect a cell across three steps, then change which state is returned. |
| **Autoencoder** | Compress four features into two. Compare originals and reconstructions in Visuals. |
| **Mini U-Net** | Segment circles and squares. Compare input, target, prediction and error maps, or load [paired files](docs/image-pairs.md). |
| **Mini Transformer** | Train on a short character cycle and generate a continuation. Try a new prompt and sampling temperature. |
| **Multi-task Network** | Set the second loss weight to 0 and inspect the gradients of each output head. |

**Empty program** starts with a single event block. Accuracy and loss can vary from one run to the next because of random initialization, shuffling and data splits.

## Write and run a program

Attach statements below `when ▶ clicked`. Drop value blocks into their input slots. Drag blocks from a category or press **/** to search the block library. Press **Enter** to insert the first match.

- **Programming** includes Events, Input / output, Variables, Control, Operators, Math, Text, Lists, Dictionaries, Functions and Files. The Variables and Functions categories also show blocks from the current project.
- **Machine learning** groups datasets, preprocessing, images, tensors, model construction, layers, training, inspection, evaluation and plots. Search for a block such as `Conv2D` to jump directly to it.

Use **Run** (Ctrl+Enter), **Pause**, **Resume** and **Stop** (Esc). **Step** highlights the first statement. **Next block** executes the highlighted statement. Training counts as one statement, and an input statement waits for a valid reply before stepping onward.

For a wider canvas, hide the block library or the output panel. On desktop, drag the divider beside the output panel or focus it and use the left and right arrow keys. Double-click the divider or press Enter to restore the default width. Use the zoom controls at the bottom of the workspace to fit all blocks on screen. Click the percentage to reset the zoom to 100%.

### Terminal and inspection

- **Run** (Ctrl+Enter) opens **Terminal** even if the output panel is hidden. You can switch tabs during a run. A prompt or an error brings Terminal back into view. Use `print` for output and `ask` to store a reply in a variable. The input field appears only when the program requests a value. Press Enter or **Send**. Invalid replies leave the prompt open. Switching tabs preserves your draft. Stop cancels a pending question. Click an output or error line to find its block.
- **Visuals** keeps a gallery of up to 24 figures per run, with list and grid views.
- **Python** shows runnable scikit-learn code for supported competition programs, with **.py** and **.ipynb** downloads. Neural programs have an educational PyTorch-style preview that uses Eidovel helpers.
- **Variables** shows globals and the current function's locals. Changed values briefly highlight. Expand collections, tensors and models to inspect their contents, shapes, trainable parameter counts, optimizer and loss. A `?` marks a size that depends on the training input. Large or deeply nested values have bounded previews.

| Input type | Example replies |
| --- | --- |
| Text | `hello world` |
| Integer | `-4`, `12` |
| Number | `3.5`, `1e-3` |
| Boolean | `yes` / `no`, `true` / `false`, `1` / `0` |
| List | `3 4 5`, `3,4,5`, `["red", "blue"]`, `[[1, 2], [3, 4]]` |

### Language conventions

List and text positions start at **1**. Slices include both endpoints. Dictionary keys are strings. Check `has key` before reading an optional key. Updating a shared list or dictionary changes the same collection wherever it is referenced.

Control blocks support conditions, counted loops, `while`, `until`, `forever`, iteration over lists and dictionaries, `break` and `continue`. Place a function definition in its own top-level stack. Set its name and parameters, call it as a statement or use its return value in an input slot. Functions read globals and keep assignments local. A function accepts up to 16 arguments. Calls are limited to 100 nested levels. Right-click a definition to create a matching call, or open Functions to choose from the current definitions.

## Work with tensors

**Tensor axes and coordinates start at 0.** Use `-1` for the last axis or position. A tensor slice includes its start and excludes its end. List and text blocks use one-based positions and include the end.

In **Shape & slice**, create `arange 0 to 6 step 1` and reshape it to `2, 3`. The two rows are `[0, 1, 2]` and `[3, 4, 5]`. Try these **Tensor math** operations on the result.

| Operation | Result | Why |
| --- | --- | --- |
| Sum on axis `0` | `[3, 5, 7]` | Adds the rows column by column |
| Mean on axis `-1` | `[1, 4]` | Averages each row |
| Mean on axis `all` | `2.5` | Reduces the entire tensor to a number |
| Matmul with its transpose | `[[5, 14], [14, 50]]` | Multiplies a 2 × 3 matrix by a 3 × 2 matrix |

Elementwise operations align shapes from the right. Adding a vector of length 3 to the matrix adds the vector to each row. Use **concat** to extend an existing axis or **stack** to introduce a new one. Reshape accepts a single `-1` to infer a missing dimension.

### Use the same blocks inside a network

Connect an **Input** or a layer output directly to a **Tensor math** or **Shape & slice** block. The result is a graph connection that supports training. For example, multiply a two-feature input by a **Parameter** with shape `in, 1` using **matmul**, then use **elementwise +** to add a bias parameter of shape `1`. Connect the result to the output of **Model from inputs**.

Graph axes count from zero within each sample. A reduction over `all` keeps one value per sample with shape `[1]`. The same convention applies to dot products and individual elements. Use **dimensions** to read the sample shape during construction.

| Blocks | Supported on graph connections |
| --- | --- |
| Arithmetic | Elementwise `+`, `−`, `×`, `÷` between two nodes or a node and a number, dot and matmul between nodes |
| Shapes and indexing | Reshape, flatten, transpose, squeeze, unsqueeze, value at indices, select, slice with step 1, concat and stack |
| Reductions | Sum, mean, min and max on a single axis or all sample axes |

For two branches, connect two graph nodes. To feed a data tensor into a network, declare an input and supply the tensor at training or prediction time. Use **Graph math → Gather** for nonconsecutive indices. Powers, argmax, standard deviation and conversion to lists operate on data outside the graph.

## From data to a competition submission

Open **Data** beside Blocks and Network. Try **Titanic** on the welcome screen or choose **Examples → Competitions**. The practice files are synthetic.

1. Add training and test CSVs together. Include the competition's sample submission when available.
2. Check the target, ID, selected features, task and metric. Choose **Labels**, **Probability**, **All classes** or a regression task according to the required answer.
3. Choose a validation method and model. Optionally compare a second model and blend their predictions.
4. **Run** builds editable blocks, trains on folds, checks the output and writes `validation.csv` and `submission.csv` to **Files**. **Experiments** keeps scores and recent predictions in this tab.
5. Download the checked CSV or open **Python** in the inspector to save the script or notebook. Attach the input files separately.

To build your own program, expand **Competitions** at the top of the left panel in **Blocks**. Choose Classification to predict a category, Regression to predict a number or Clustering to group similar rows. Select features, connect an estimator to **Fit**, and store the fitted model in a variable. Use **Predict** as often as needed. Validation, scoring, blending, template alignment and file export are separate steps. **Data** can inspect the CSVs of a custom program without changing its blocks.

Try **Data → Clustering** to group customers from one unlabeled CSV and inspect group sizes in Visuals.

See the [data and competitions guide](docs/competitions.md) for examples, validation, model options and export limits.

## Use your own data

1. Click **Files** in the top toolbar. In the drawer on the left, click **Add files** or drop a UTF-8 CSV, JSON or TXT file into the panel. Click the filename to open its preview. A CSV needs a header with distinct column names.
2. Click **+ Read block** and connect the resulting statement under the start block. A named file can be reused across runs in this tab. To select a file each time, use **Programming → Files → read** with **choose at run**. When the program pauses, click **Use file** beside a compatible file or add one. **Stop** cancels the request.
3. CSV produces a table. JSON produces values, lists or dictionaries. TXT produces text. For a JSON list of records, connect **table from rows** and enter `*` for the columns.
4. Choose **Tables → dataset from table**, select classification or regression and enter the target column. Use `*` for every other column or enter feature names in order, separated by commas. Features must be numeric. Classification assigns integer IDs to classes. Regression keeps fractional targets.
5. To save data, predictions or a training report, use **export** in the Files category. Open **Files → Results** and click **Download**. A later write to the same result name replaces that result.

CSV prediction exports include the winning label and each class probability for every input row. The chart samples large batches for readability. When evaluating a second dataset, Eidovel matches named classes to the trained output order.

**Preprocessing** can drop incomplete rows, fill missing values, one-hot encode categories, standardize columns or scale them by their minimum and maximum. To avoid learning from test rows, provide the training table in **fit on (optional)** when transforming held-out data. An unseen category produces zeros in that feature's indicator columns.

Files stay in memory until you refresh or close the tab. Each CSV can use up to 128 MiB, each JSON or TXT file up to 8 MiB and each model or weights file up to 32 MiB. The tab holds up to 100 files and 192 MiB in total. Download individual items or export the whole project to keep them. Importing a project with files replaces the library. Importing a blocks-only project keeps the current library.

## Build a network

### Start on the canvas

1. Choose **Examples → Empty program**, open **Network** and select **XOR**. This creates a draft with data, layers, a loss, an optimizer and training settings. **Blank graph** starts with a single input for your own data.
2. Select a layer to edit its properties. **Insert** places a layer after the selection. **Branch** starts a parallel path. Drag a layer from the library onto a node to choose the starting point directly.
3. Join branches with **Add branches** or **Concat**. Drag from a bottom port to a top port, click the two ports in turn, or choose sources in the properties. Mark the final layers as **Model output**. Drag a card to move it. **Fit** brings the diagram into view.
4. Check sample shapes and parameter counts. Select a warning to locate the problem. **Apply to blocks** writes the model to the program. **Discard** cancels the draft. Apply before switching to Blocks, running, or exporting. Applied diagrams keep their card positions when you reopen the project.
5. Press **Run** and open **Visuals** for the training curve. Use **Show block** on a saved layer to inspect its definition.

**Network** recognizes simple layer stacks and functional models. For models assembled inside loops or functions, keep the construction logic in **Blocks**. After running, choose **Last run** to inspect the concrete layers and connections for that execution. Choose **Create editable copy** for a separate declaration with the captured input dimensions and operations. It starts with fresh parameters. The original loop or function remains in the project. If a snapshot contains shared weights, edit its definition in Blocks to preserve those ties.

### Design a reusable module

1. Open **Autoencoder → Network**. Shift-click the first Dense and Tanh, or select each card and enable **Select for module**. Enter a name such as Encoder and choose **Create module**. The editor derives the ports from the edges crossing the selection. From Blocks, right-click a compatible operation and choose **Create module from branch…**.
2. Select the new call and choose **Open definition**. Use the breadcrumb to return. **Update module** applies to all its calls. **Expand here** turns an independent call into editable layers at this location. Choose **Modules → Duplicate** to make a separate definition.
3. In **Network → Modules**, test one input per port, compare outputs and inspect the gradient of the first output value. **Test one sample** also works on the current draft. These tests use fresh weights. Run the program and open **Activations** or **Gradients** to inspect actual trained values at an epoch.
4. **Modules → Export…** saves the definition and its dependencies. The optional attachment is a complete model checkpoint. Import can rename an incoming module and add its checkpoint to Files. Use **Transfer weights** to choose which values to reuse.
5. For a width based on the input, choose **Match input**, **Half input** or **Double input**. Half rounds down to at least one feature. Drop an output wire on blank space to see suggested operations. For different branch widths, preview a Dense projection or switch to Concat. **Undo** reverses the draft change.

**Repeat** feeds a module's result into the next call. **Own** gives each copy its own parameters. **Shared** ties them. For the Residual module at width 16, three copies have 1,632 parameters with separate weights or 544 with shared weights. A module can expose named numeric settings. Use a dictionary on its Settings socket or edit the corresponding fields in Network.

**Scan over time** takes a sequence and an optional starting state. A two-input cell can return just the next state. For multiple states, return an output followed by the updated states in input order. Supply a pair or list of starting states, or leave them empty for zeros. A binary step mask preserves state at skipped steps. Detach cuts the gradient across steps. Training reuses the cell's weights. Use **Sequence step** in Network to compare the same layer at different times.

### Train structured outputs

The last axis contains class scores. Cross-entropy accepts integer labels shaped like the preceding axes. For example, a batch of scores shaped `[12, 8, 8, 2]` takes a target shaped `[12, 8, 8]`. An ignored label is `-1`. Attention masks control access to inputs, while target masks control the loss. Use **Predict head** to get all positions.

After **Compile**, set one loss multiplier per output as needed. A zero multiplier silences that objective. You can clip the global gradient norm, accumulate batches and scale the learning rate for groups of layers. Layer and output numbers start at 1. **Network → Weights → Transfer weights** compares compatible slots with a saved model. Choose exact shapes or overlapping coordinates. The result is a separate checkpoint. Resume it with fresh optimizer state.

**Mini Transformer** makes a character dictionary, splits each text into windows and shifts labels by one character. IDs 0–3 represent padding, unknown, start and end. Use the same dictionary when generating. The first input is a token window and the second is an optional mask. Temperature 0 selects the most likely available token. A positive temperature enables top-k and top-p sampling. Generation stops at the end token or the step limit. Use one step to inspect a single choice. The tiny bundled corpus is intended to show the mechanics of generation.

### Explore individual neurons and weights

Run **XOR** and open **Network → Neurons**. Choose a sample or enter a new one with **Edit input**. For several input tensors, enter one flat list per input in the displayed order. Classification predictions show probabilities. Regression predictions show the model outputs.

| View | What to try |
| --- | --- |
| **Architecture** | Edit layer blocks and connections. Apply a draft before opening other views. |
| **Neurons** | Choose a Dense connection for its weight, gradient, input and contribution. Select a Dense neuron for its bias. Blue means positive, red means negative and thickness follows absolute magnitude. Rings indicate bias and fills encode activations. Gray connections indicate data flow. |
| **Weights** | Select a layer and tensor, inspect a heatmap and choose an element. Change slice axes for filters and larger tensors. Use the arrow keys to move between elements. |
| **Activations** | Follow one example through the network. Explore a convolution window, pooling, activation functions, recurrent states, embeddings or a head of attention. |
| **Gradients** | See parameter derivatives for the selected sample loss. Select a specific output and unit to differentiate its prediction instead. Independent output branches can have zero gradients. |

Use the sign, minimum magnitude and strongest-link filters to simplify a dense graph. **Selected links** follows immediate neighbors and **Trace paths** follows upstream and downstream connections. Zoom out to group units. A grouped circle shows the mean activation and a bundle shows the connection with the largest absolute value. Choose **Individual units** to move through a wide layer. **Show flow** highlights successive layers. **Reverse flow** follows the gradient direction.

For **Digits CNN**, open **Activations**, select Conv2D and choose a feature map and output pixel. The input window, filter and contributions move together. Each kernel value applies to every position using that filter and input channel. Attention maps show coefficients for the current sample. The learned projection matrices are in **Weights**. Probes run in inference mode. Dropout's optional training preview samples a new mask without changing the model.

### Change a model without writing code

1. Run **Set weights by hand** and open **Network → Neurons → Initialize**. For a stack without a declared input, enter the shape of one sample. Initialization creates a separate copy at epoch zero.
2. Select a line or an element in **Weights**, enter a number and press **Apply**. The prediction changes immediately. **Reset value** restores that element and **Discard edits** restores the whole frame.
3. **Freeze value** fixes one parameter. **Freeze neuron** fixes a Dense neuron's incoming weights and bias. A shared parameter is fixed at every use. The gradient view still shows the mathematical derivative.
4. **Save copy** writes a new model to **Files**. Load it with **+ Read block** to use the changes in a program. To continue a fitted checkpoint, connect **Resume**. A new run of the original blocks still builds the original model. Project export includes saved copies.

The final checkpoint retains its optimizer state and recorded metrics. A copy made from a different historical frame is an inference model with the selected weights. Only the final checkpoint has matching optimizer state. If early stopping restored an earlier epoch, **Latest** returns to the restored weights.

### Replay training

The bottom slider follows the current run. Step through snapshots, choose playback speed or return to **Live**. For manual optimizers the slider follows update steps. The selected sample stays fixed during playback. Predictions, activations and gradients are recomputed from each recorded set of weights. The displayed sample gradient can differ from a training batch gradient.

**History → Save history** saves a separate `.eidovel.history.json` archive. Open it later with **History → Open history**. Clear **Include sample inputs and targets** before sharing if these rows are private. A replay without samples can use your own input. Regular project export preserves model checkpoints and metrics. Save a separate history file before starting a new run to keep the entire slider.

The studio keeps up to eight recent models, 1,001 frames per trace and 48 MiB of frame weights in total. Large models use a wider interval. Older traces can shrink to the final checkpoint or be evicted. Sample storage is limited to the first 64 rows and 2 MiB per trace. History files have a 112 MiB limit.

### Shapes and automatic sizes

Badges beside blocks show the input and output shapes without the batch axis. Unknown dimensions display as `?` in Network. Checks use information available before execution. Some values, such as a file's contents or a user's reply, become available only at runtime.

Use **Auto** on an eligible input or Dense layer to derive its size from training data. **Manual** turns the suggested size into an editable value. The automatic size blocks also support feature width, class count, binary and regression targets, hidden width, attention heads and vocabulary size. Hidden width is a starting suggestion. A Sequential model takes its input shape from the training batch.

### Build with blocks

Choose Iris, XOR, Spiral, Blobs or Digits, build your own dataset or construct tensors from lists. The first input axis counts samples. For tabular data, use finite values of shape `[rows, features]` and one target per row. For one prediction with two features, use `[[0, 1]]` to keep the batch dimension.

1. Store a **Sequential** block in a variable and fill its slots in order. Alternatively, start with **new model** and use **add layer** statements.
2. Choose layers from Dense, BatchNorm, Dropout, Flatten and Reshape. Dense is linear with bias. Insert ReLU, LeakyReLU, Tanh, Sigmoid, Softmax, GELU or ELU as separate blocks. An XOR model can use `Dense(16) → ReLU → Dense(2)`.
3. Connect an optimizer (Adam, AdamW, SGD or RMSprop) and a loss to **compile**. Set the learning rate on the optimizer. Match the output width and activation to the task.
4. **Train** with inputs, targets, epochs and batch size. Inspect the training report, evaluate on held-out data or use **predict**.

| Task | Output blocks | Loss | Targets |
| --- | --- | --- | --- |
| Classification with K classes | `Dense(K)` or `Dense(K) → Softmax` | CrossEntropy | Integer class IDs from 0 to K−1, shape `[rows]` |
| Binary classification | `Dense(1)` or `Dense(1) → Sigmoid` | BCE | 0 or 1, shape `[rows]` or `[rows, 1]` |
| Scalar regression | Usually `Dense(1)` | MSE, MAE or Huber | Numeric targets, shape `[rows]` or `[rows, 1]` |

For classification, a bare output Dense produces logits. Eidovel uses the corresponding logits loss and converts predictions to probabilities. With explicit Softmax or Sigmoid, it uses those probabilities directly. A single-output Softmax is invalid for regression. New Dense blocks keep the width you select. Legacy compound Dense blocks in older projects retain their automatic final-layer sizing.

### Reuse a group of layers

Right-click a **Sequential** block and choose **Save layers as component…**. Name the component, select its first and last layer, and choose whether matching Dense widths become a parameter. Use **Components** to insert the definition into another Sequential stack or apply it to a branch. You can also build a definition directly and use **component width** in number inputs.

Choose **own** for separate weights on each use. Choose **shared** for a common encoder with matching input shapes and widths. The shared parameters receive gradients from both paths and count once in the model total.

### Connect branches

In **Functional model**, create an **Input** with the shape of one sample. Leave out the batch axis. For example, enter `4` for a row of four features. Save the input in a variable so that each use refers to the same node.

A residual network can start with this stack.

1. Store the input in `x`. Apply `Dense(4)` to `x` and apply `ReLU` to that result.
2. Add the result to `x` with **add branches**. Both branches have width 4. To join features instead, use **concat** on axis `-1` to produce width 8.
3. Apply `Dense(3)` to the result. Connect `x` and the last output to **Model from inputs … to outputs …**. Compile with CrossEntropy for three classes.

For several inputs or outputs, use **pair** or a list. Keep the same order for graph nodes, input tensors, targets and per-output losses. The batch size must match across tensors. **Inside the network → predict output** selects one output by number. Layers and outputs start at **1**.

In **Two inputs · two outputs**, the first branch predicts a sum and the second predicts XOR. Use **Inside the network → accuracy of output** or **confusion matrix of output** with output 2 and the XOR labels. To measure total loss, connect both targets to **Evaluate → loss**. The resulting number is the sum of the two losses.

### Images and camera

- **Digits** loads 800 labeled grayscale images locally. Each sample has shape `[8, 8, 1]` and pixels in `[0, 1]`.
- **Image Classifier** opens **Files** during execution. Give each class a distinct name and add several PNG or JPEG files. You can also select a parent folder with one subfolder per class. Choose **Use dataset**. The example fits a CNN on 16 × 16 RGB samples and then asks for a new image. Keep the test photo separate from the training set.
- **Load image** reads one local file. **Take photo with camera** waits for **Start camera** and browser permission on localhost or HTTPS. Choose **Take photo** to send a single frame to the program. Capture or cancellation stops the video tracks. The block requests no audio.
- Convert a single RGB image to a model input with **resize → normalize pixels → image to tensor batch**. This produces `[1, height, width, 3]`. Use grayscale for one channel. To inspect a batch, choose a zero-based index in **tensor to image** and connect it to **show image**.
- **Augmentation** offers random rotation, reflection, crop with resize, brightness shifts and pixel noise. Apply these blocks to the training batch. Each execution samples new transformations. Keep the validation and test images unchanged.

### Sequences and attention

**Convolution** includes 1D and 2D filters, max pooling, average pooling and global average pooling. Samples use channels last. A time series has shape `[steps, features]` and an image has shape `[height, width, channels]`. Flatten or pool the output before a scalar or class prediction.

**Text data** builds a vocabulary from training texts. Encode new texts with that same vocabulary and length. Padding uses ID `0`, unknown words use `1` and learned word IDs start at `2`. Use **Embedding** to turn each ID into a feature vector. RNN, LSTM and GRU can return their final output or all steps.

**Attention** includes LayerNorm, positional encoding, Attention, SelfAttention and MultiHeadAttention. Choose a number of heads that divides the feature width. For separate query, key and value sequences, use the three-input attention block in **Functional model**.

Use sequence lengths to build padded inputs and a mask. Connect the sequence and mask to **Masked attention**. Enable causal masking when a position may attend only to itself and earlier positions. **Masked mean** averages the valid steps. With the paired sequence and mask inputs, shorter batches can be padded to the declared maximum length. For separate query, key and value inputs, align the key and mask lengths.

### Define a training step

In **Formulas**, build an activation using `x` and arithmetic or unary functions. Including `weight` creates a trainable coefficient per channel, initialized to 1. Inspect a value or derivative at a chosen input. For a custom numeric loss, combine `prediction` and `target`. The loss block takes the mean of the result.

In **Manual training**, put **compute gradients** inside a loop on a compiled model. Read the batch loss, parameter values or gradients before adding **optimizer step** or **custom step**. A custom step updates one state tensor per parameter, then computes the next weight using the updated state. For momentum, try `0.9 × state + gradient` and `weight − learning rate × state`. Each step consumes the gradients. **Clear gradients** discards a pending step. Save after completing a step to retain the learned values and optimizer state.

### Validation, stopping and schedules

Before **train**, add blocks from **Training controls** for the same model.

- Reserve a fraction of the training rows or supply separate validation inputs and targets. A three-way split gives training, validation and test datasets. Use the test set for final evaluation.
- **Early stopping** tracks loss or accuracy. Choose the minimum improvement that resets the waiting period and how many epochs to wait. **Restore best** keeps the best weights even if the improvement was smaller than that minimum. **Save best** writes a checkpoint to **Files** whenever its own metric improves.
- Choose one learning-rate schedule. StepLR changes the rate at intervals, ExponentialLR changes it each epoch, CosineAnnealingLR follows a cosine curve and ReduceLROnPlateau reacts to a stalled metric.
- Inspect metric history, the last recorded value or the best epoch. Validation metrics require validation data. Accuracy monitoring requires a single classification output. **Reset training options** clears these settings.
- Export the training report as CSV to compare epochs, losses, accuracy when available, validation metrics and learning rates.

### Plot and inspect

In **Visuals**, draw line charts, scatter plots, histograms, bars, heatmaps, matrices and images. Give lines the same chart name and different series names to compare them. Use **add point** inside a loop. Chart settings cover titles, axis labels, colors, grids and legends where applicable. Open a chart full screen or download it as a PNG. The training chart can show loss, accuracy and the learning rate. Loss and accuracy use separate vertical scales aligned by epoch.

Use **show architecture** to trace connections, sample shapes and parameter counts. Select a layer to find its block. After training, **Inside the network** exposes weights, biases and layer outputs. Try a histogram of weights or a heatmap of activations for a small input batch.

### Reuse a trained network

After a run, **Files → Snapshots** contains trained models, available global dictionaries and tables, and reports stored in variables. Look under **Results** for files already saved explicitly by the program. Snapshots with the same name are replaced on later runs. Click the project name and choose **Export project** to bundle these files with the blocks. Terminal history and original images from the picker stay outside this bundle.

To keep a named copy during a run, add **save model** or **save weights**. Select **Download** to keep an individual file. You can import the project or add a downloaded file to **Files** in another tab.

| File | How to use it |
| --- | --- |
| `.eidovel.model.json` | **Load model** into a variable and connect that variable to **predict**. The file includes layers, connections, compile settings, input shapes, available feature and class names, and learned weights. |
| `.eidovel.weights.json` | Build and compile a matching architecture, including activation blocks and branch connections. **Load weights** into the model. The optimizer and learning rate can differ. |

Run the same preprocessing on new inputs and keep the original column order. Eidovel checks names when both the model and inputs supply them. Both formats preserve BatchNorm running statistics.

### Continue training

1. In **Files**, preview a model and check its saved epoch. Click **+ Read block** and connect **Load model** after the data preparation statements. A loaded model can immediately predict or evaluate.
2. Connect **Training → Resume** to the loaded model, inputs and targets in the original order. Set the **additional** epochs and batch size. Replace the old build, compile and train steps if you want to skip the initial fit.
3. If the model used a separate validation dataset, supply it again before Resume. To reuse a saved vocabulary, read its JSON snapshot. To apply learned transformations, read the corresponding training table and use it in **fit on**.

**Resume** continues with the saved weights, optimizer state, epoch and metric history. When early stopping restores the best weights, Resume continues from that best epoch. **Train** starts a fresh fit. Legacy models without training state and weights-only files support inference. Training supports up to 2,000 additional epochs per call and 100,000 recorded epochs per model.

## Practical limits

Use small models and batches for classroom experiments. Training happens on the current device. CPU fallback can take longer, particularly for convolutions and recurrent layers. Pause and Stop take effect between training epochs.

| Resource | Limit |
| --- | --- |
| Tensor | 16 axes, 4,194,304 values |
| Table | 200,000 rows, 4,096 columns, 2,000,000 cells for general operations, 36,000,000 for numeric CSV input |
| Functional model | Up to 64 inputs and 64 outputs, 256 layers |
| Formula | Up to 96 terms and operations |
| Custom optimizer | One state tensor per trainable parameter tensor |
| Input sample | Up to 65,536 values for a functional input or labeled RGB image |
| Training | Up to 2,000 epochs per fit |
| Recurrent layer | 1,024 steps per sample |

## Development

| Command | Purpose |
| --- | --- |
| `npm test` | Run core Vitest tests on the CPU backend |
| `npm run typecheck` | Check both TypeScript workspaces |
| `npm run build` | Build the studio in `apps/studio/dist` |
| `npm run preview` | Serve that build at [localhost:4173](http://localhost:4173) |

- [Core](packages/core/src) contains the interpreter (`interpreter.ts`), value types (`ir.ts`), input parsing (`input.ts`), language operations (`language.ts`), model inspection (`network.ts`), TensorFlow.js execution (`engine.ts`), datasets, tensors and examples. `python.ts` and `networkPython.ts` generate the preview.
- [Studio](apps/studio/src) uses React, Vite and Blockly. `App.tsx` and `RunControl.ts` manage execution. `Panel.tsx`, `Variables.tsx`, `charts.ts` and `terminal.css` implement the side panel. `Workspace.tsx` manages the canvas.
- Tensor operations live in `tensorOps.ts`. Tables and file formats use `table.ts`, `dataFiles.ts`, `files.ts` and `modelFile.ts`. `project.ts` packages workspace state and files. Studio manages the library through `fileLibrary.ts`, `FilesDrawer.tsx` and `FilesPanel.tsx`.
- `images.ts`, `imageOps.ts` and `ImagePicker.tsx` handle pixels, labeled samples and explicit image requests. `graph.ts`, `advancedLayers.ts` and `nativeNetwork.ts` build and inspect the network. `training.ts` handles validation and schedules. `visuals.ts` and the studio's chart components connect plot blocks to the gallery.
- To add a block, register it in `blocks.ts` or the relevant `*Blocks.ts` module. Check the category, defaults and search in `toolbox.ts`, `spawn.ts` and `Palette.tsx`. Implement the operation and preview in core and add [tests](packages/core/test).

See [DESIGN.md](DESIGN.md) for the product and language design.

## License

Eidovel code is licensed under [MIT](LICENSE). The bundled [Blockly media](apps/studio/public/blockly-media) is licensed under Apache-2.0.

[Digits](packages/core/src/data/DIGITS.md) adapts [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49) by E. Alpaydin and C. Kaynak (1998), UCI Machine Learning Repository, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The bundled sample contains 80 training images per class. Eidovel scales the 8 × 8 pixels to 0–1 and makes its own split.
