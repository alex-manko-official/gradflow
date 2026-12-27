import { useEffect, useMemo, useRef, useState } from 'react';
import * as Blockly from 'blockly';
import { CATEGORIES, type CategoryDef } from './blocks';
import { COLORS } from './theme';

interface Props {
  workspace: Blockly.WorkspaceSvg | null;
  onSpawned?: () => void;
}

/**
 * Left-hand palette. A category is a sticky vertical tab; hovering/clicking it
 * opens a column of draggable block chips. Dragging a chip onto the workspace
 * or clicking it spawns the block.
 *
 * Chips are real Blockly flyout blocks rendered through a hidden flyout-less
 * approach: we create the Blockly block directly at the cursor on drop/click to
 * keep the implementation simple and reliable.
 */
export default function Palette({ workspace, onSpawned }: Props) {
  const [active, setActive] = useState<string>('data');
  const [query, setQuery] = useState('');
  const flyoutRef = useRef<HTMLDivElement | null>(null);
  const dragRef = useRef<{ category: string; type: string } | null>(null);

  const category = useMemo(() => CATEGORIES.find((c) => c.id === active) ?? CATEGORIES[0], [active]);

  const filtered = useMemo(() => {
    if (!query.trim()) return null;
    const q = query.trim().toLowerCase();
    const hits: { cat: CategoryDef; type: string }[] = [];
    for (const c of CATEGORIES) {
      for (const t of c.blocks) {
        const label = blockLabel(t).toLowerCase();
        if (label.includes(q) || t.toLowerCase().includes(q)) hits.push({ cat: c, type: t });
      }
    }
    return hits;
  }, [query]);

  useEffect(() => {
    // close search on Escape
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setQuery('');
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const spawn = (type: string) => {
    if (!workspace) return;
    try {
      Blockly.Events.setGroup(true);
      const block = workspace.newBlock(type);
      attachDefaultShadows(block, workspace);
      block.initSvg();
      block.render();
      const metrics = workspace.getMetricsManager().getViewMetrics(true);
      // Drop the block into the visible part of the workspace, slightly random
      // so repeated clicks do not pile up in one spot. No view scrolling.
      const x = metrics.left + metrics.width * 0.5 + Math.random() * 60;
      const y = metrics.top + metrics.height * 0.25 + Math.random() * 60;
      block.moveBy(x, y);
      block.select();
      Blockly.Events.setGroup(false);
      onSpawned?.();
    } catch (e) {
      console.error('spawn failed', type, e);
    }
  };

  return (
    <aside className="palette" aria-label="Block palette">
      <div className="palette-search">
        <input
          type="search"
          placeholder="Search blocks…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          aria-label="Search blocks"
        />
      </div>

      {filtered ? (
        <div className="palette-floating-results">
          <div className="palette-results-title">
            {filtered.length} match{filtered.length === 1 ? '' : 'es'}
          </div>
          {filtered.length === 0 && <p className="palette-empty">No blocks match “{query}”.</p>}
          {filtered.map(({ cat, type }) => (
            <button key={type} type="button" className="palette-result" onClick={() => spawn(type)}>
              <span className="chip-dot" style={{ background: cat.colour }} />
              <span className="palette-result-label">{blockLabel(type)}</span>
              <span className="palette-result-cat">{cat.label}</span>
            </button>
          ))}
        </div>
      ) : (
        <div className="palette-body">
          <nav className="palette-tabs" role="tablist" aria-label="Categories">
            {CATEGORIES.map((c) => (
              <button
                key={c.id}
                type="button"
                role="tab"
                aria-selected={c.id === active}
                title={c.hint}
                className={`palette-tab${c.id === active ? ' is-active' : ''}`}
                style={c.id === active ? { borderLeftColor: c.colour, color: COLORS.ink } : undefined}
                onClick={() => setActive(c.id)}
              >
                <span className="palette-tab-dot" style={{ background: c.colour }} />
                {c.label}
              </button>
            ))}
          </nav>

          <div className="palette-flyout" ref={flyoutRef}>
            <div className="palette-flyout-head">
              <span className="chip-dot" style={{ background: category.colour }} />
              <div>
                <h3>{category.label}</h3>
                <p>{category.hint}</p>
              </div>
            </div>
            <div className="palette-chips">
              {category.blocks.map((type) => (
                <button
                  key={type}
                  type="button"
                  className="block-chip"
                  draggable
                  onDragStart={(e) => {
                    dragRef.current = { category: category.id, type };
                    e.dataTransfer.setData('text/gradflow-block', type);
                    e.dataTransfer.effectAllowed = 'copy';
                  }}
                  onDragEnd={() => {
                    dragRef.current = null;
                  }}
                  onClick={() => spawn(type)}
                  title={`Add "${blockLabel(type)}" to the workspace`}
                >
                  <span className="block-chip-rail" style={{ background: category.colour }} />
                  <span className="block-chip-label">{blockLabel(type)}</span>
                  <span className="block-chip-plus" aria-hidden>
                    +
                  </span>
                </button>
              ))}
            </div>
            <p className="palette-hint">Click to add at the centre of the view, or drag onto the workspace.</p>
          </div>
        </div>
      )}
    </aside>
  );
}

/** Sensible default numbers for empty number slots when a block is added from the palette. */
const DEFAULT_NUMBERS: Record<string, number> = {
  UNITS: 8,
  LR: 0.01,
  PERCENT: 20,
  RATE: 0.2,
  EPOCHS: 50,
  BATCH: 16,
  SECONDS: 1,
  TIMES: 3,
  INDEX: 1,
  FROM: 0,
  TO: 5,
  AMOUNT: 0.1,
  A: 0,
  B: 0,
  DELTA: 1,
  DIVIDEND: 0,
  DIVISOR: 1,
  NUM: 0,
  NUMBER_TO_CHECK: 0,
  LOW: 0,
  HIGH: 1,
  VALUE: 0,
};

function attachDefaultShadows(block: Blockly.Block, workspace: Blockly.WorkspaceSvg): void {
  for (const input of block.inputList) {
    if (input.type !== Blockly.inputs.inputTypes.VALUE) continue;
    if (input.connection?.targetConnection) continue;
    const name = input.name;
    const conn = input.connection;
    if (!conn) continue;
    // text_join: add two default text chunks so the block is usable immediately.
    if (block.type === 'text_join') {
      if (name === 'ADD0' || name === 'ADD1') {
        const shadow = workspace.newBlock('text');
        shadow.setShadow(true);
        (shadow as Blockly.BlockSvg).initSvg();
        conn.connect(shadow.outputConnection!);
      }
      continue;
    }
    if (name in DEFAULT_NUMBERS) {
      const shadow = workspace.newBlock('math_number');
      shadow.setShadow(true);
      (shadow as Blockly.BlockSvg).initSvg();
      shadow.setFieldValue(DEFAULT_NUMBERS[name], 'NUM');
      shadow.render();
      conn.connect(shadow.outputConnection!);
    }
  }
}

/** Friendly palette label derived from the block type. */
export function blockLabel(type: string): string {
  const map: Record<string, string> = {
    gradflow_when_clicked: 'when ▶ clicked',
    gradflow_show: 'show …',
    gradflow_set: 'set … to …',
    gradflow_change: 'change … by …',
    gradflow_shape: 'shape of …',
    gradflow_list_item: 'item … of …',
    gradflow_list_length: 'length of …',
    gradflow_wait: 'wait … seconds',
    gradflow_if: 'if … then',
    gradflow_repeat: 'repeat … times',
    gradflow_stop: 'stop program',
    gradflow_dataset: 'dataset [Iris]',
    gradflow_shuffle: 'shuffle …',
    gradflow_split: 'split … test …%',
    gradflow_split_part: 'train / test part of …',
    gradflow_features: 'features of …',
    gradflow_labels: 'labels of …',
    gradflow_classes: 'classes of …',
    gradflow_tensor: 'tensor from list …',
    lists_create_with: 'list [ … ]',
    gradflow_normalise: 'normalise …',
    gradflow_slice: 'rows … to …',
    gradflow_noise: 'add noise …',
    gradflow_tensor_rows: 'rows of …',
    gradflow_tensor_cols: 'columns of …',
    gradflow_new_model: 'new model',
    gradflow_dense: 'Dense layer …',
    gradflow_dropout: 'Dropout …',
    gradflow_flatten: 'Flatten',
    gradflow_add_layer: 'add layer … to model',
    gradflow_compile: 'compile model …',
    gradflow_train: 'train model …',
    gradflow_last_report: 'last training report',
    gradflow_final_loss: 'final loss',
    gradflow_final_acc: 'final training accuracy',
    gradflow_losses: 'loss history',
    gradflow_epochs: 'epochs trained',
    gradflow_plot: 'plot loss curve',
    gradflow_accuracy: 'accuracy of model …',
    gradflow_loss: 'loss of model …',
    gradflow_confusion: 'confusion matrix of …',
    gradflow_predict: 'predict …',
    gradflow_show_probs: 'show probabilities …',
    gradflow_clear_visuals: 'clear visuals',
    math_arithmetic: 'number + number',
    math_single: 'sqrt / abs / round',
    math_modulo: 'number mod number',
    math_random_int: 'random a to b',
    logic_compare: 'compare a = b',
    logic_operation: 'and / or',
    logic_negate: 'not',
    text_join: 'join text …',
  };
  return map[type] ?? type;
}
