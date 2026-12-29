import { useMemo, useState } from 'react';
import * as Blockly from 'blockly';
import { Search } from 'lucide-react';
import { CATEGORIES, type CategoryDef } from './blocks';
import { mathLabels, spatialLabels } from '@gradflow/core';
import CategoryIcons from './CategoryIcons';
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
    const words = query.toLowerCase().split(/[\s/_-]+/).filter(Boolean);
    if (!words.length) return null;
    const hits: { cat: CategoryDef; type: string; label: string }[] = [];
    for (const c of CATEGORIES) {
      for (const t of c.blocks) {
        const label = blockLabel(t);
        const searchable = [label, t, c.label].join(' ').toLowerCase();
        if (words.every(word => searchable.includes(word))) hits.push({ cat: c, type: t, label });
      }
    }
    return hits;
  }, [query]);

  const spawn = (type: string) => {
    if (!workspace) return;
    if (spawnBlock(workspace, type)) {
      setQuery('');
      onSpawned?.();
    }
  };

  return (
    <div className="palette" aria-label="Block palette">
      {workspace && <CategoryIcons workspace={workspace}/>}
      <div className="palette-search-wrap">
        <div className="palette-search">
          <Search size={16} aria-hidden />
          {!query && <kbd>/</kbd>}
          <input
            type="search"
            placeholder="Search blocks"
            onFocus={() => workspace?.getToolbox()?.clearSelection()}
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
              if (e.key === 'Enter' && !e.nativeEvent.isComposing && filtered?.length) {
                e.preventDefault();
                spawn(filtered[0].type);
              }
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
          <p className="palette-hint">Select a block to add it. Enter adds the first match.</p>
        </div>
      )}
    </div>
  );
}

/** Friendly palette label derived from the block type. */
function blockLabel(type: string): string {
  const map: Record<string, string> = {
    gradflow_when_clicked: 'when ▶ clicked',
    gradflow_show: 'print / show …',
    gradflow_ask: 'ask for input → variable',
    gradflow_clear_terminal: 'clear terminal',
    gradflow_read_file: 'read CSV / JSON / TXT file',
    gradflow_write_file: 'export CSV / JSON / TXT file',
    gradflow_save_model: 'save trained model',
    gradflow_load_model: 'load trained model',
    gradflow_save_weights: 'save weights',
    gradflow_load_weights: 'load weights',
    gradflow_tensor_binary: 'elementwise + − × ÷ power · broadcast',
    gradflow_tensor_dimensions: 'tensor shape as list',
    gradflow_tensor_arange: 'arange / range',
    gradflow_tensor_matmul: 'matmul · matrix multiply',
    gradflow_tensor_concat: 'concatenate tensors',
    gradflow_tensor_select: 'select index by axis',
    gradflow_tensor_std: 'std · standard deviation',
    gradflow_table_min_max: 'min-max normalization',
    gradflow_table_one_hot: 'one-hot encoding',
    gradflow_table_mean_missing: 'fill missing with mean',
    gradflow_table_standardize: 'standardize columns · z-score',
    gradflow_dataset_from_table: 'dataset from table',
    gradflow_dataset_from_lists: 'dataset from lists',
    gradflow_linear: 'Dense layer …',
    gradflow_compile_network: 'compile model …',
    gradflow_sequential: 'Sequential model',
    gradflow_batchnorm: 'BatchNorm',
    gradflow_relu: 'ReLU',
    gradflow_leaky_relu: 'LeakyReLU',
    gradflow_gelu: 'GELU',
    gradflow_elu: 'ELU',
    gradflow_optimizer_adam: 'Adam',
    gradflow_optimizer_adamw: 'AdamW',
    gradflow_optimizer_rmsprop: 'RMSprop',
    gradflow_optimizer_sgd: 'SGD',
    gradflow_loss_crossentropy: 'Cross entropy',
    gradflow_loss_bce: 'Binary cross entropy (BCE)',
    gradflow_loss_mae: 'Mean absolute error (MAE)',
    gradflow_loss_mse: 'Mean squared error (MSE)',
    gradflow_loss_huber: 'Huber loss',
    variables_get: 'get variable …',
    gradflow_define: 'define function …',
    gradflow_call: 'call function → value',
    gradflow_call_stmt: 'call function',
    gradflow_for_dict: 'for each key and value in …',
    gradflow_dict: 'create dictionary',
    gradflow_return: 'return …',
    math_number: 'number',
    logic_boolean: 'true / false',
    controls_if: 'if / else if / else',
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
    gradflow_split_part: 'train / validation / test part of …',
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
    gradflow_graph_input: 'Input · sample shape',
    gradflow_auto_shape: 'Auto · sample shape from data',
    gradflow_auto_size: 'Auto · output units / classes / width / heads',
    gradflow_backward: 'compute gradients · backward',
    gradflow_formula_step: 'custom optimizer step',
    gradflow_formula_at: 'formula value / derivative',
    gradflow_parameter: 'parameter · weight / gradient / state',
    gradflow_graph_apply: 'apply layer to input or branch',
    gradflow_graph_merge: 'add / subtract / multiply / average branches · residual',
    gradflow_graph_concat: 'concatenate branches',
    gradflow_graph_model: 'functional model · inputs to outputs',
    gradflow_graph_pair: 'pair · multiple inputs / outputs / losses',
    gradflow_graph_attention: 'attention · query, key, value',
    gradflow_layer_activation: 'activations · layer output',
    gradflow_layer_values: 'weights and bias of layer',
    gradflow_predict_head: 'predict output branch',
    gradflow_conv1d: 'Conv1D · sequence convolution',
    gradflow_conv2d: 'Conv2D · image convolution',
    gradflow_multihead_attention: 'MultiHeadAttention · multiple heads',
    gradflow_self_attention: 'SelfAttention',
    gradflow_avgpool1d: 'AvgPool1D · average pooling',
    gradflow_avgpool2d: 'AvgPool2D · average pooling',
    gradflow_globalavgpool1d: 'GlobalAvgPool1D · global average pooling',
    gradflow_globalavgpool2d: 'GlobalAvgPool2D · global average pooling',
    gradflow_maxpool1d: 'MaxPool1D · max pooling',
    gradflow_maxpool2d: 'MaxPool2D · max pooling',
    gradflow_accuracy_head: 'accuracy of output branch',
    gradflow_confusion_head: 'confusion matrix of output branch',
    gradflow_three_way: 'split train / validation / test',
    gradflow_fit_holdout: 'use validation data',
    gradflow_fit_stopping: 'early stopping',
    gradflow_fit_checkpoint: 'checkpoint · save best model',
    gradflow_fit_step: 'StepLR · learning rate schedule',
    gradflow_fit_cosine: 'CosineAnnealingLR · learning rate',
    gradflow_module_call: 'Use module · reusable graph',
    gradflow_module_define: 'Define module · inputs and outputs',
    gradflow_module_setting: 'Module setting · named number',
    gradflow_module_scan: 'Scan recurrent cell · state and mask',
    gradflow_module_repeat: 'Repeat module · own or shared weights',
    gradflow_generate_text: 'Generate text · top k, top p and temperature',
    gradflow_language_batch: 'Next-character tokens, targets or mask',
    gradflow_shape_pairs: 'Shape images and segmentation masks',
    gradflow_move_pixels: 'Rotate and shift images or masks',
    gradflow_fit_gradient: 'Clip gradients and accumulate batches',
    gradflow_image_loader: 'Image data loader',
    gradflow_image_loader_batch: 'Load image batch',
    gradflow_image_loader_field: 'Image batch field',
    gradflow_image_loader_count: 'Image batch count',
    gradflow_image_augment: 'Augment images',
    gradflow_image_augment_pairs: 'Augment images with masks',
    gradflow_train_loader: 'Train on image batches',
    gradflow_dimension: 'Compute dimension · size expression',
    gradflow_mask_numeric: 'Mask numeric targets · MSE / MAE',
    gradflow_fit_decay: 'Weight decay',
    gradflow_fit_group_decay: 'Weight decay for group of layers',
    gradflow_fit_smoothing: 'Label smoothing',
    gradflow_fit_warmup: 'Learning rate warmup',
    gradflow_fit_onecycle: 'One cycle learning rate',
    gradflow_fit_stage: 'Add learning rate stage',
    gradflow_fit_group: 'Learning rate for group of layers',
    gradflow_fit_weight: 'Weight loss per output',
    gradflow_fit_plateau: 'ReduceLROnPlateau · learning rate',
    gradflow_fit_exponential: 'ExponentialLR · learning rate',
    gradflow_image_camera: 'take a photo · webcam',
    gradflow_visual_architecture: 'show model architecture',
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
  const key=type.replace(/^gradflow_/,'');
  if(Object.hasOwn(mathLabels,key))return mathLabels[key as keyof typeof mathLabels];
  if(Object.hasOwn(spatialLabels,key))return spatialLabels[key as keyof typeof spatialLabels];
  return map[type] ?? type.replace(/^gradflow_/, '').replaceAll('_', ' ');
}
