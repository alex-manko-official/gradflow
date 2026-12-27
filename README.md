# Gradflow

**A block-based visual language for learning machine learning and neural networks.**

Snap Scratch-style blocks together, train real neural networks in the browser, and watch every number — loss curves, accuracy, confusion matrices and class probabilities — live. Every program also reads as PyTorch-style Python in the side panel.

The product and language specification lives in [`DESIGN.md`](DESIGN.md).

---

## Quick start

Requirements: Node.js 20+ (tested on Node 24) and npm.

```bash
npm install
npm run dev          # http://localhost:5173
```

| Command | What it does |
|---|---|
| `npm run dev` | Start the studio at `http://localhost:5173` (strict port) |
| `npm run build` | Type-check and build the studio into `apps/studio/dist` |
| `npm run preview` | Serve the production build at `http://localhost:4173` |
| `npm test` | Run the core unit tests (Vitest, CPU backend) |
| `npm run typecheck` | Type-check both packages |

No API keys, no server: the studio runs entirely in the browser on TensorFlow.js (WebGL when available, CPU otherwise) and loads the Iris dataset from a bundled CSV.

---

## What works

- **Visual program = a stack of blocks.** A program starts with `when ▶ clicked` and flows top-to-bottom. Reporters plug into slots: `Dense layer`, `dataset [Iris]`, `features of …`, `labels of …`, `accuracy of model …`.
- **Palette.** Scratch-style: the left sidebar is Blockly's native category toolbox (Events, Values, Control, Operators, Datasets, Tensors, Model, Training, Evaluate) with a flyout that shows real rendered blocks — the same shapes, colours and shadowed default slots (`units 8`, `epochs 50`, `dataset Iris`) you get when you drop them. Drag a block from the flyout onto the canvas, or click it to add it at the centre of the view. The search box on top filters all blocks; click a result to add it.
- **Real training.** `new model` → `add Dense layer` → `compile` (Adam/SGD, learning rate, cross-entropy/MSE) → `train` for N epochs with a batch size. The last Dense layer is the output layer: `softmax` + cross-entropy for classification, a single linear unit + MSE for regression.
- **Live visuals.** Loss curve (and accuracy) during training, prediction-probability bars, single accuracy bars, and a confusion matrix, all drawn on canvas.
- **Run controls.** `▶ Run` (Ctrl+Enter), `❚❚ Pause`, `▶ Resume`, `Step` / `▸ Next block` (single-step, one statement at a time with the current block highlighted), `■ Stop` (Esc). Errors highlight the offending block and appear in the console with a hint.
- **Console.** Timestamped `show` output; click a line to jump to the block that printed it.
- **PyTorch preview.** The blocks you see are translated live into `torch.nn` / `torch.optim` code.
- **Examples.** *XOR* (16 ReLU → 2 linear, Adam 0.03, 400 epochs, reaches 100%), *Iris* (80/20 split, 100% test accuracy), *Linear regression* (`y = 2x + 1`, MSE), and an empty starter.
- **Projects.** The current workspace autosaves to `localStorage`; `Export` downloads a `.gradflow.json` file and `Import` opens one.

> Note on datasets: Iris ships as a bundled CSV; XOR, Spiral and Blobs are generated deterministically in code. (`DESIGN.md` also sketches a Digits dataset on the backlog.)
- **Bundled datasets.** Iris (150 rows × 4 features, 3 classes), XOR, Spiral (150 points, 3 classes) and Blobs (90 points, 3 clusters). Iris ships as a CSV; the synthetic sets are generated deterministically in code. *Shuffle* and *split* randomise the order (splits stay class-balanced).

### Data model in one paragraph

Values are typed: `dataset`, `split`, `tensor {shape, data}`, `model`, `layer`, `report`, `prediction`, plus plain numbers, strings, booleans and lists. `show` prints tensors with their shape and first rows (`[150, 4] [[5.1, 3.5, …], …]`). Labels are integer class indices; training reports carry the per-epoch loss history. Wrong shapes produce a readable error naming the block, not a stack trace.

---

## Repository layout

```
packages/core/          @gradflow/core — no UI, runs in Node and the browser
  src/ir.ts             value types, GradflowError, value formatting
  src/tensor.ts         tensor helpers
  src/datasets.ts       bundled datasets + iris.csv
  src/engine.ts         tfjs-layers: build, compile, train, evaluate, confusion
  src/interpreter.ts    WorkspaceRunner: generator-based AST interpreter (pause/step/stop)
  src/python.ts         workspace → PyTorch preview
  src/examples.ts       starter / XOR / Iris / regression workspaces
  test/                 vitest: engine + interpreter + stepping
apps/studio/            @gradflow/studio — React 18 + Vite + Blockly 11
  src/blocks.ts         Gradflow block definitions + palette categories
  src/toolbox.ts        category toolbox data (previews serialized with default shadows)
  src/Workspace.tsx     Blockly inject / load / save / highlight / click-to-add
  src/Palette.tsx       search box over the toolbox (adds results to the workspace)
  src/spawn.ts          creates a block with default shadows for search results
  src/Panel.tsx         Visuals / Python / Console tabs
  src/charts.ts         canvas chart renderers
  src/App.tsx           shell, run control, examples, import/export
  src/styles.css        "field notebook" visual language
  public/blockly-media/ Blockly sprites and sounds (Apache-2.0, bundled for offline use)
```

The interpreter is **not** a code generator: it walks the Blockly JSON AST with a generator, so pausing, single-stepping and stopping in the middle of training work natively.

### Adding a block

1. Add its JSON definition to `apps/studio/src/blocks.ts` and list its type in `CATEGORIES`.
2. Implement its semantics in `packages/core/src/interpreter.ts` (statement → `execStatement`, reporter → `evalExpr`).
3. Optional: translate it in `packages/core/src/python.ts`, and add a test in `packages/core/test/`.

---

## Design notes

The look is a *field notebook* rather than a typical dark AI dashboard: warm paper (`#F8F5EF`), ink (`#1F1B16`), a single emerald accent (`#2F6F4E`), tabular monospace for numbers and code, Space Grotesk UI type. Block colours follow Scratch's convention (events amber, control orange, operators green) but muted to sit on paper.

Keyboard: `Ctrl+Enter` run, `Esc` stop. Clicking a console line or a palette search result focuses its block.

---

## License

MIT (see [`LICENSE`](LICENSE)). Bundled Blockly media assets are Apache-2.0.
