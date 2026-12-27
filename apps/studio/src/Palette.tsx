import { useMemo, useState } from 'react';
import * as Blockly from 'blockly';
import { CATEGORIES, type CategoryDef } from './blocks';
import { spawnBlock } from './spawn';

interface Props {
  workspace: Blockly.WorkspaceSvg | null;
  onSpawned?: () => void;
}

/**
 * Left-hand palette overlay: search box over Blockly's native category toolbox.
 *
 * The categories and the flyout with real rendered blocks are Blockly's own
 * toolbox (configured in Workspace.tsx via buildPaletteToolbox). This component
 * only renders the search field and a compact result list. Clicking a result
 * spawns the block on the workspace; Escape clears the search.
 */
export default function Palette({ workspace, onSpawned }: Props) {
  const [query, setQuery] = useState('');

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return null;
    const hits: { cat: CategoryDef; type: string; label: string }[] = [];
    for (const c of CATEGORIES) {
      for (const t of c.blocks) {
        const label = blockLabel(t);
        if (label.toLowerCase().includes(q) || t.toLowerCase().includes(q)) hits.push({ cat: c, type: t, label });
      }
    }
    return hits;
  }, [query]);

  const spawn = (type: string) => {
    if (!workspace) return;
    if (spawnBlock(workspace, type)) onSpawned?.();
  };

  return (
    <div className="palette" aria-label="Block palette">
      <div className="palette-search-wrap">
        <div className="palette-search">
          <input
            type="search"
            placeholder="Search blocks…"
            value={query}
            onChange={(e) => {
              const value = e.target.value;
              setQuery(value);
              // searching hides the flyout so the results overlay is clean
              const ws = workspace;
              if (!ws) return;
              try {
                if (value.trim()) ws.getToolbox()?.clearSelection();
              } catch {
                /* toolbox not ready yet */
              }
            }}
            onKeyDown={(e) => {
              if (e.key === 'Escape') {
                setQuery('');
                e.stopPropagation();
              }
            }}
            aria-label="Search blocks"
          />
        </div>
      </div>

      {filtered && (
        <div className="palette-floating-results">
          <div className="palette-results-title">
            {filtered.length} match{filtered.length === 1 ? '' : 'es'}
          </div>
          {filtered.length === 0 && <p className="palette-empty">No blocks match “{query}”.</p>}
          {filtered.map(({ cat, type, label }) => (
            <button key={type} type="button" className="palette-result" onClick={() => spawn(type)}>
              <span className="chip-dot" style={{ background: cat.colour }} />
              <span className="palette-result-label">{label}</span>
              <span className="palette-result-cat">{cat.label}</span>
            </button>
          ))}
          <p className="palette-hint">Click to add at the centre of the view. Drag a block straight from a category flyout to place it.</p>
        </div>
      )}
    </div>
  );
}

/** Friendly palette label derived from the block type. */
function blockLabel(type: string): string {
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
