# Gradflow — design & mechanics

> A block-based visual language for learning ML and neural networks.
> Drag blocks together like Scratch; train real neural networks in the browser; watch every number.

Gradflow is an **educational, block-based language** for machine learning. Programs are vertical stacks of interlocking blocks (not node graphs). It runs fully in the browser (TensorFlow.js, WebGL / CPU), needs no install and no server, and every program can be read as PyTorch-style Python in the side panel.

---

## 1. Product principles

1. **Blocks are real ML, not a toy.** Every block maps 1:1 to a real operation (`Dense`, `ReLU`, `Adam`, `cross-entropy`, `train epochs`). The Python panel shows the equivalent code.
2. **Shape hints everywhere.** Every reporter block shows the tensor shape it produces (`[150,4]`, `[120]`, `[3]`). Wrong shapes give a clear human error before the run: *"Dense expects a 1-D or 2-D tensor, got [4,4,4]"*.
3. **Textbook ML in one stack.** The palette is organised in the compute graph order: **Data → Model → Train → Evaluate → Visualise**.
4. **Step-by-step execution.** Run, pause, stop, single-step. The currently executing block is highlighted; the console prints each `show` with a timestamp.
5. **Learn by experimenting.** Real datasets (Iris, XOR, Spiral, Digits) and real training, with live loss curves, probability bars and accuracy.

**Audience:** students who have never trained a network, and teachers who want a visual intro to ML. Interface is **English-only**.

### Positioning vs. similar tools
| Tool | What it does | What Gradflow does differently |
|---|---|---|
| Scratch | event-driven stories & games | ML-first: the program *is* a pipeline, and the blocks are data/model ops |
| Blockly / Made-with-Code | generic block programming | domain blocks for tensors, datasets, layers, optimisers |
| Teachable Machine | train a classifier from images, no code | Gradflow shows the *algorithm*: layers, loss, epochs, learning rate |
| Keras / PyTorch | real libraries | Gradflow shows the equivalent Python side-by-side |
| Node-graph NN builders | connect nodes on a canvas | Gradflow uses Scratch-like stacks, which are far easier for beginners |

---

## 2. Language mechanics

### 2.1 Kinds of blocks
- **Hat block** — starts a program: `when ▶ clicked`.
- **Statement block** — does something: `set x to …`, `train model …`.
- **Reporter block** — produces a value and plugs into a slot: `load dataset [Iris]`, `accuracy of model …`.
- **Value block** — a derived reporter: `<tensor>.shape`, `<split>.train`, `<report>.final loss`.

Color follows role (Scratch-like, muted palette):

| Role | Color | Examples |
|---|---|---|
| Events | amber | `when ▶ clicked` |
| Control | orange | `wait`, `if`, `repeat` |
| Operators | green | `+ - × ÷`, comparisons, `random`, `round` |
| Data (tensors) | teal | `tensor`, `[[1,2],[3,4]]`-style list, `shape of`, `normalise`, `slice`, `add noise` |
| Dataset | blue | `dataset [Iris]`, `shuffle`, `split`, `train part`, `features`, `column`, `classes` |
| Model | violet | `new model`, `Dense`, `Dropout`, `add layer`, `compile` |
| Training | pink | `train`, `final loss`, `final accuracy`, `loss history` |
| Evaluate | cyan | `accuracy`, `predict`, `confusion`, `show probabilities` |
| Output / values | slate | `show`, `print`, `set`, `change`, `named`, `x`, `list`, `item` |

### 2.2 Value types (runtime)

| Type | Description | `shape` |
|---|---|---|
| `number` | JS number | — |
| `string` | text | — |
| `boolean` | flag | — |
| `list` | JS array (strings allowed) | — |
| `tensor` | `{dtype: float32,int32; shape: number[]; data: Float32Array}` | e.g. `[120,4]` |
| `dataset` | `{rows, columns, labels, names}` — tabular, features numeric, one label column | — |
| `split` | `{train: dataset, test: dataset}` | — |
| `model` | `{layers: LayerSpec[], compiled?: CompileSpec, tf?: tf.LayersModel}` | — |
| `report` | `{losses: number[], accs: number[], epochs: number}` | — |
| `prediction` | `{probs: number[], index: number}` | — |

`shape` is a language feature: a **Shape** block reports it for any value: tensor → `[150,4]`, number → `scalar`, dataset → `120 rows`.

### 2.3 Built-in blocks (MVP)

**Start**
- `when ▶ clicked` — the entry point.

**Output & values**
- `show [value]` — prints to console; for a tensor shows first rows and shape.
- `say [value]` — same, semantic sugar for learners.
- `set [name] to [value]` / `change [name] by [n]` / `[name]` reporter.
- `[<tensor>] shape` — reporter.
- `list of [a] [b]`-style: `[ ][ ][ ]` (Blockly `lists_create_with`).
- `item [i] of [list/tensor]`.
- `length of [list/tensor]`.

**Control**
- `wait [n] seconds` (also yields to UI).
- `if [cond] then [do]`.
- `repeat [n] times [do]`.
- `stop` — halt the program.
- Program-wide **Run / Pause / Step / Stop**. Execution is a generator-based interpreter, so it's resumable.

**Operators**
- arithmetic `+ - × ÷ mod`, comparisons `= ≠ < ≤ > ≥`, `and/or/not`, `random from a to b`, `round`.
- `join [a] [b]` (strings), `[number] + [number]` etc. — Blockly `math_*` and `logic_*`.

**Data (blue)**
- `dataset [Iris]` → built-in: **Iris** (150×4, 3 classes), **XOR** (4×2, 2 classes), **Spiral** (150×2, 3 classes), **Random blobs** (90×2, 3 classes).
- `shuffle [dataset]`.
- `split [dataset] test [p] %` → `split`.
- `[split] train part` / `[split] test part` → dataset.
- `features of [dataset] (label column [name])` → tensor `[n, f]`.
- `column [name] of [dataset]` → tensor `[n]` (labels encoded as indices 0..k-1).
- `classes of [dataset]` → list of class names.
- `normalise [tensor]` → z-score tensor (2-D: per column).
- `slice [tensor] rows [a] to [b]` → tensor.

**Model (violet)**
- `new model` → empty sequential model.
- `layer Dense [units] activation [relu|tanh|sigmoid|linear]` → layer spec (reporter).
- `layer Dropout [rate]` → layer spec.
- `add [layer] to [model]` → statement (mutates the model).
- `compile [model] optimiser [SGD|Adam] lr [0.01] loss [MSE|Cross-entropy]` → model.
- `model info of [model]` → block count / "not compiled".

**Training (pink)**
- `train [model] on inputs [tensor] labels [tensor] epochs [n] batch [b]` → `report`.
  - Runs the training loop **incrementally** (one epoch at a time) so the UI stays responsive, updates a live loss curve, and respects Pause/Stop.
  - History keeps `loss` and `acc` per epoch.
- `final loss of [report]`, `final accuracy of [report]`, `losses of [report]` (list). 
- `plot [report]` → draws the loss curve in the visual panel.

**Evaluate (cyan)**
- `accuracy of [model] on inputs [tensor] labels [tensor]` → number (fraction).
- `confusion of [model] on inputs [tensor] labels [tensor]` → matrix list.
- `show probabilities [model] on [tensor]` → bar chart of class probabilities for the **first** row of the tensor (or all rows if small).
- `predict class of [model] on [tensor]` → number (predicted index for the first row).
- `k classes of [model]`? not needed.

**Control of display**: `clear visuals` (clears charts/bars), `print shape`? use `show`.

### 2.4 Runtime semantics

- **AST** comes straight from Blockly (`Blockly.serialization.workspaces.save(ws)`), executed by our own interpreter — no JS codegen.
- **Interpreter** is an async state machine over the block stack: supports `pause`, `resume`, `step`, `stop`, bubbling of `stop` (exception).
- **Training** calls a per-epoch callback (`tick()`), which checks pause/stop and updates history + live chart. Between epochs it yields to the event loop (`setTimeout(0)`) so the UI repaints.
- **Values & errors**: every error is wrapped as `GradflowError` with block id; the UI highlights the block in red and prints a friendly message in the console. Common cases handled:
  - model not compiled before `train`
  - no layers added
  - label tensor length ≠ input rows
  - label tensor non-integer / out of range
  - `classes != max index + 1` (sparse CE needs class count) → message explains.
- **Serialisation**: workspace JSON saved to `localStorage['gradflow:project']`, export/import as `*.gradflow.json`. Template examples are loaded from `examples/` and stored in the same format.
- **Python panel**: pure function `workspaceToPython(workspace)` reads the Blockly AST and emits a PyTorch-style script:
  ```python
  import torch, torch.nn as nn
  train = load_iris() ; train, test = split(train, 0.2)
  model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))
  opt = torch.optim.Adam(model.parameters(), lr=0.01)
  for epoch in range(60):
      ...  # forward/backward/step
  print(accuracy(model, test))
  ```
  Unknown blocks become comments; it covers the blocks used in the examples.

### 2.5 Visualisation panel (right side, tabbed with Python)
- **Loss chart** — drawn on `<canvas>`, updates every epoch during training.
- **Probability bars** — per-sample class probabilities with class names.
- **Shape badge** — the `shape` reporter always shows it; `show` prints tensors nicely.
- **Console** — timestamped log of `show`/`say`, errors in red, links to blocks.

---

## 3. UX / visual direction (handmade, not "default AI")

- Palette: warm cream paper `#F8F5EF`, ink `#1F1B16`, one accent — deep emerald `#2F6F4E`; block colours are muted classic-scratch-inspired but desaturated.
- Type: **Space Grotesk** for UI headings, **IBM Plex Mono** for code & numbers (bundled locally via `@fontsource` so it works offline).
- Feel: *field notebook + technical instrument* — thin rules, small caps labels, tabular numbers. Signature element: the Scratch-style block palette — Blockly's own category toolbox with a flyout of real rendered blocks (default shadows visible), docked on the left. No glassmorphism, no purple gradients, no 3D blobs.
- Layout: palette (left 190–244px, Blockly's own category toolbox + flyout of real rendered blocks, search box on top) · workspace (centre, Blockly grid) · inspector (right 380px: Python / Visuals / Console tabs) · bottom status bar (Run / Step / Stop, block count, PyTorch badge).
- Responsive down to 1024px; touch drag works via Blockly.

---

## 4. Architecture

```
gradflow/
├── packages/
│   └── core/            @gradflow/core — no UI, tested with vitest
│       ├── ir.ts        Value & layer types, GradflowError
│       ├── datasets.ts  Iris (bundled), XOR, Spiral, Blobs
│       ├── tensor.ts    tensor helpers (create, shape, slice, normalise, argmax)
│       ├── model.ts     LayerSpec, CompileSpec → tf.Sequential
│       ├── engine.ts    Engine: datasets, compile, train (per-epoch), evaluate
│       ├── interpreter.ts  generator-based AST interpreter (pause/step/stop)
│       ├── python.ts    AST → PyTorch code
│       ├── examples.ts  built-in demo workspaces (as Blockly JSON)
│       └── index.ts
├── apps/
│   └── studio/          React + Vite
│       ├── src/blocks.ts      Blockly block definitions + generators
│       ├── src/toolbox.ts     category toolbox JSON (block previews with shadows)
│       ├── src/Palette.tsx    search box over the native toolbox/flyout
│       ├── src/spawn.ts       search-result block creation with default shadows
│       ├── src/App.tsx        shell, toolbar, tabs
│       ├── src/Workspace.tsx  Blockly mount + Python generation + project I/O
│       ├── src/Panel.tsx      Visuals (canvas) + Python + Console
│       ├── src/run.ts         hooking Interpreter to UI
│       └── src/styles.css
├── tests (vitest, in core) + apps/studio e2e smoke (manual until CI)
├── DESIGN.md  this file
├── README.md
├── LICENSE (MIT)
```

Stack: **TypeScript 5, React 18, Vite 6, Blockly 11, TensorFlow.js 4 (tfjs + tfjs-backend-cpu fallback)**, `@fontsource/space-grotesk`, `@fontsource/ibm-plex-mono`, Zod-free. Bundle size target < 2.5 MB gz; tfjs is lazy-loaded only when a model/training block runs.

**Data details**
- Iris: bundled `iris.csv` (150 rows, columns sepal_length, sepal_width, petal_length, petal_width, species).
- XOR: 4 points `(0,0)→0, (0,1)→1, (1,0)→1, (1,1)→0`.
- Spiral: 3 classes, 50 points each, radius/angle spiral with noise (seeded RNG) — non-linear, needs hidden layers.
- Blobs: 3 Gaussian clusters.

---

## 5. Milestones (all done in this iteration = "MVP v0.1")

| # | Milestone | Done when |
|---|---|---|
| 0 | Spec & repo | this DESIGN.md, README, MIT, GitHub public repo |
| 1 | Core runtime | vitest: datasets, tensor ops, compile+train XOR reaches 100%, Iris ≥ 90% |
| 2 | Blockly layer | blocks registered, toolbox with 9 groups, palette UI |
| 3 | Interpreter + UI | Run/Pause/Step/Stop, block highlight, console output |
| 4 | Vertical slices | demo **XOR** and **Iris** run end-to-end in browser |
| 5 | Inspector | live loss chart, probability bars, Python panel |
| 6 | Projects | autosave localStorage, examples menu, export/import, clear |
| 7 | Polish | fonts, responsive, empty state, error highlighting |
| 8 | Local run | dev server on `http://localhost:5173`, verified by curl |

## 6. Backlog (after v0.1)

- Convolutional layers + Digits / webcam (Teachable-Machine mode)
- Regression + scatter plot visualisation
- User-defined blocks ("my blocks") and loops over data
- Lessons mode (guided tasks with block traps, XOR, Iris, Overfitting)
- More Python coverage, copy button, share via URL hash
- Deployment to GitHub Pages, contribution docs, ADR

## 7. Risks

| Risk | Mitigation |
|---|---|
| Blockly v11 API churn | pin version, typed wrapper in `blocks.ts` |
| tfjs bundle is heavy | lazy dynamic import; CPU backend fallback; keep engine separate |
| Training blocks UI thread | epoch-by-epoch loop with `await yield` between epochs |
| Shape/type errors confusing for beginners | validate in interpreter, human-readable `GradflowError`, highlight block |
| Pause isn't instant during `model.fit` | use `fitDataset`? No — manual epoch loop: `tf.tidy` + `optimizer.minimize` per batch, so pause/stop is checked per batch |
