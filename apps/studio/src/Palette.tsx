import { useMemo, useState } from 'react';
import * as Blockly from 'blockly';
import { Search } from 'lucide-react';
import { CATEGORIES, type CategoryDef } from './blocks';
import { mathLabels, spatialLabels } from '@eidovel/core';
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
    const seen=new Set<string>();
    for (const c of CATEGORIES) {
      for (const t of c.blocks) {
        const label = blockLabel(t);
        const searchable = [label,t,c.label,c.id.startsWith('comp-')?'competitions competitive ml kaggle sklearn scikit-learn':''].join(' ').toLowerCase();
        if (!seen.has(t) && words.every(word => searchable.includes(word))) {
          hits.push({cat:c,type:t,label});seen.add(t);
        }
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
    eidovel_when_clicked: 'when ▶ clicked',
    eidovel_show: 'print / show …',
    eidovel_ask: 'ask for input → variable',
    eidovel_clear_terminal: 'clear terminal',
    eidovel_ml_task: 'task · predict category / number · classification regression clustering',
    eidovel_ml_kmeans:'K-means · clustering · group similar rows',
    eidovel_ml_features:'feature columns · test ID',
    eidovel_ml_prepare:'preprocessing · imputation scaling encoding',
    eidovel_ml_folds:'cross-validation · K-fold stratified group time series',
    eidovel_ml_fit:'fit estimator · train',
    eidovel_ml_predict:'predict · labels / probability / values',
    eidovel_ml_ensemble:'ensemble · blend fitted models',
    eidovel_ml_oof:'out-of-fold predictions',
    eidovel_ml_evaluate:'evaluate · validation metrics',
    eidovel_ml_align:'align submission to sample · check IDs',
    eidovel_ml_forest:'random forest',
    eidovel_ml_tree:'decision tree',
    eidovel_ml_linear:'logistic regression / ridge',
    eidovel_ml_sgd:'linear SGD · stochastic gradient descent',
    eidovel_ml_svm:'linear support vector machine · SVC',
    eidovel_ml_knn:'K nearest neighbors · KNN',
    eidovel_ml_dense:'dense · MLP',
    eidovel_submission: 'check submission · Kaggle template',
    eidovel_prediction_rows: 'table of predictions · test IDs',
    eidovel_score: 'score · ROC-AUC F1 precision recall RMSE R² IoU Dice mAP',
    eidovel_fold_rows: 'fold rows · stratified · group · time series',
    eidovel_group: 'group by · mean count min max sum',
    eidovel_join: 'join · merge tables',
    eidovel_encode: 'label encoding · target mean',
    eidovel_clip: 'clip · outliers',
    eidovel_deduplicate: 'deduplicate · unique rows',
    eidovel_read_file: 'read CSV / JSON / TXT file',
    eidovel_write_file: 'export CSV / JSON / TXT file',
    eidovel_save_model: 'save trained model',
    eidovel_load_model: 'load trained model',
    eidovel_save_weights: 'save weights',
    eidovel_load_weights: 'load weights',
    eidovel_tensor_binary: 'elementwise + − × ÷ power · broadcast',
    eidovel_tensor_dimensions: 'tensor shape as list',
    eidovel_tensor_arange: 'arange / range',
    eidovel_tensor_matmul: 'matmul · matrix multiply',
    eidovel_tensor_concat: 'concatenate tensors',
    eidovel_tensor_select: 'select index by axis',
    eidovel_tensor_std: 'std · standard deviation',
    eidovel_table_min_max: 'min-max normalization',
    eidovel_table_one_hot: 'one-hot encoding',
    eidovel_table_mean_missing: 'fill missing with mean',
    eidovel_table_standardize: 'standardize columns · z-score',
    eidovel_dataset_from_table: 'dataset from table',
    eidovel_dataset_from_lists: 'dataset from lists',
    eidovel_linear: 'Dense layer …',
    eidovel_compile_network: 'compile model …',
    eidovel_sequential: 'Sequential model',
    eidovel_batchnorm: 'BatchNorm',
    eidovel_relu: 'ReLU',
    eidovel_leaky_relu: 'LeakyReLU',
    eidovel_gelu: 'GELU',
    eidovel_elu: 'ELU',
    eidovel_optimizer_adam: 'Adam',
    eidovel_optimizer_adamw: 'AdamW',
    eidovel_optimizer_rmsprop: 'RMSprop',
    eidovel_optimizer_sgd: 'SGD',
    eidovel_loss_crossentropy: 'Cross entropy',
    eidovel_loss_bce: 'Binary cross entropy (BCE)',
    eidovel_loss_mae: 'Mean absolute error (MAE)',
    eidovel_loss_mse: 'Mean squared error (MSE)',
    eidovel_loss_huber: 'Huber loss',
    variables_get: 'get variable …',
    eidovel_define: 'define function …',
    eidovel_call: 'call function → value',
    eidovel_call_stmt: 'call function',
    eidovel_for_dict: 'for each key and value in …',
    eidovel_dict: 'create dictionary',
    eidovel_return: 'return …',
    math_number: 'number',
    logic_boolean: 'true / false',
    controls_if: 'if / else if / else',
    eidovel_set: 'set … to …',
    eidovel_change: 'change … by …',
    eidovel_shape: 'shape of …',
    eidovel_list_item: 'item … of …',
    eidovel_list_length: 'length of …',
    eidovel_wait: 'wait … seconds',
    eidovel_if: 'if … then',
    eidovel_repeat: 'repeat … times',
    eidovel_stop: 'stop program',
    eidovel_dataset: 'dataset [Iris]',
    eidovel_shuffle: 'shuffle …',
    eidovel_split: 'split … test …%',
    eidovel_split_part: 'train / validation / test part of …',
    eidovel_features: 'features of …',
    eidovel_labels: 'labels of …',
    eidovel_classes: 'classes of …',
    eidovel_tensor: 'tensor from list …',
    lists_create_with: 'list [ … ]',
    eidovel_normalise: 'normalise …',
    eidovel_slice: 'rows … to …',
    eidovel_noise: 'add noise …',
    eidovel_tensor_rows: 'rows of …',
    eidovel_tensor_cols: 'columns of …',
    eidovel_new_model: 'new model',
    eidovel_dense: 'Dense layer …',
    eidovel_dropout: 'Dropout …',
    eidovel_flatten: 'Flatten',
    eidovel_add_layer: 'add layer … to model',
    eidovel_compile: 'compile model …',
    eidovel_train: 'train model …',
    eidovel_graph_input: 'Input · sample shape',
    eidovel_auto_shape: 'Auto · sample shape from data',
    eidovel_auto_size: 'Auto · output units / classes / width / heads',
    eidovel_backward: 'compute gradients · backward',
    eidovel_formula_step: 'custom optimizer step',
    eidovel_formula_at: 'formula value / derivative',
    eidovel_parameter: 'parameter · weight / gradient / state',
    eidovel_graph_apply: 'apply layer to input or branch',
    eidovel_graph_merge: 'add / subtract / multiply / average branches · residual',
    eidovel_graph_concat: 'concatenate branches',
    eidovel_graph_model: 'functional model · inputs to outputs',
    eidovel_graph_pair: 'pair · multiple inputs / outputs / losses',
    eidovel_graph_attention: 'attention · query, key, value',
    eidovel_layer_activation: 'activations · layer output',
    eidovel_layer_values: 'weights and bias of layer',
    eidovel_predict_head: 'predict output branch',
    eidovel_conv1d: 'Conv1D · sequence convolution',
    eidovel_conv2d: 'Conv2D · image convolution',
    eidovel_multihead_attention: 'MultiHeadAttention · multiple heads',
    eidovel_self_attention: 'SelfAttention',
    eidovel_avgpool1d: 'AvgPool1D · average pooling',
    eidovel_avgpool2d: 'AvgPool2D · average pooling',
    eidovel_globalavgpool1d: 'GlobalAvgPool1D · global average pooling',
    eidovel_globalavgpool2d: 'GlobalAvgPool2D · global average pooling',
    eidovel_maxpool1d: 'MaxPool1D · max pooling',
    eidovel_maxpool2d: 'MaxPool2D · max pooling',
    eidovel_accuracy_head: 'accuracy of output branch',
    eidovel_confusion_head: 'confusion matrix of output branch',
    eidovel_three_way: 'split train / validation / test',
    eidovel_fit_holdout: 'use validation data',
    eidovel_fit_stopping: 'early stopping',
    eidovel_fit_checkpoint: 'checkpoint · save best model',
    eidovel_fit_step: 'StepLR · learning rate schedule',
    eidovel_fit_cosine: 'CosineAnnealingLR · learning rate',
    eidovel_module_call: 'Use module · reusable graph',
    eidovel_module_define: 'Define module · inputs and outputs',
    eidovel_module_setting: 'Module setting · named number',
    eidovel_module_scan: 'Scan recurrent cell · state and mask',
    eidovel_module_repeat: 'Repeat module · own or shared weights',
    eidovel_generate_text: 'Generate text · top k, top p and temperature',
    eidovel_language_batch: 'Next-character tokens, targets or mask',
    eidovel_shape_pairs: 'Shape images and segmentation masks',
    eidovel_move_pixels: 'Rotate and shift images or masks',
    eidovel_fit_gradient: 'Clip gradients and accumulate batches',
    eidovel_image_loader: 'Image data loader',
    eidovel_image_loader_batch: 'Load image batch',
    eidovel_image_loader_field: 'Image batch field',
    eidovel_image_loader_count: 'Image batch count',
    eidovel_image_augment: 'Augment images',
    eidovel_image_augment_pairs: 'Augment images with masks',
    eidovel_train_loader: 'Train on image batches',
    eidovel_dimension: 'Compute dimension · size expression',
    eidovel_mask_numeric: 'Mask numeric targets · MSE / MAE',
    eidovel_fit_decay: 'Weight decay',
    eidovel_fit_group_decay: 'Weight decay for group of layers',
    eidovel_fit_smoothing: 'Label smoothing',
    eidovel_fit_warmup: 'Learning rate warmup',
    eidovel_fit_onecycle: 'One cycle learning rate',
    eidovel_fit_stage: 'Add learning rate stage',
    eidovel_fit_group: 'Learning rate for group of layers',
    eidovel_fit_weight: 'Weight loss per output',
    eidovel_fit_plateau: 'ReduceLROnPlateau · learning rate',
    eidovel_fit_exponential: 'ExponentialLR · learning rate',
    eidovel_image_camera: 'take a photo · webcam',
    eidovel_visual_architecture: 'show model architecture',
    eidovel_last_report: 'last training report',
    eidovel_final_loss: 'final loss',
    eidovel_final_acc: 'final training accuracy',
    eidovel_losses: 'loss history',
    eidovel_epochs: 'epochs trained',
    eidovel_plot: 'plot loss curve',
    eidovel_accuracy: 'accuracy of model …',
    eidovel_loss: 'loss of model …',
    eidovel_confusion: 'confusion matrix of …',
    eidovel_predict: 'predict …',
    eidovel_show_probs: 'show probabilities …',
    eidovel_clear_visuals: 'clear visuals',
    math_arithmetic: 'number + number',
    math_single: 'sqrt / abs / round',
    math_modulo: 'number mod number',
    math_random_int: 'random a to b',
    logic_compare: 'compare a = b',
    logic_operation: 'and / or',
    logic_negate: 'not',
    text_join: 'join text …',
  };
  const key=type.replace(/^eidovel_/,'');
  if(Object.hasOwn(mathLabels,key))return mathLabels[key as keyof typeof mathLabels];
  if(Object.hasOwn(spatialLabels,key))return spatialLabels[key as keyof typeof spatialLabels];
  return map[type] ?? type.replace(/^eidovel_/, '').replaceAll('_', ' ');
}
