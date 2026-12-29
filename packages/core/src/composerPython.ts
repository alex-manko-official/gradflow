import { pickBlock, type AstBlock } from './interpreter';

type Expr = (b: AstBlock | null) => string;

export function composerPython(block: AstBlock, expr: Expr): string | undefined {
  const name = block.type.slice('gradflow_'.length);
  const arg = (key: string, fallback = 'None') => {
    const child = pickBlock(block.inputs?.[key]);
    return child ? expr(child) : fallback;
  };
  const metric = JSON.stringify(block.fields?.METRIC ?? 'loss');
  const index = () => '(' + arg('INDEX', '1') + ' - 1)';
  switch (name) {
    case 'auto_shape': return 'sample_shape_of(' + arg('DATA') + ')';
    case 'auto_size': return 'infer_size(' + arg('DATA') + ', ' + JSON.stringify(block.fields?.MODE ?? 'output') + ')';
    case 'graph_input': return 'Input(sample_shape(' + arg('SHAPE') + '))';
    case 'mask_numeric': return 'masked_targets(' + arg('TARGETS') + ', keep=' + arg('MASK') + '.bool())';
    case 'mask_targets': return arg('TARGETS') + '.masked_fill(~' + arg('MASK') + '.bool(), -1)';
    case 'graph_apply': return arg('LAYER') + '(' + arg('SOURCE') + ')';
    case 'graph_pair': return '[' + arg('A') + ', ' + arg('B') + ']';
    case 'graph_attention': return arg('LAYER') + '(' + ['Q','K','V'].map(k => arg(k)).join(', ') + ')';
    case 'graph_merge': {
      const pair = arg('A') + ', ' + arg('B');
      const op = String(block.fields?.OP ?? 'add');
      return op === 'average' ? 'torch.stack([' + pair + ']).mean(0)' :
        'torch.' + (op === 'subtract' ? 'sub' : op === 'multiply' ? 'mul' : 'add') + '(' + pair + ')';
    }
    case 'graph_concat': return 'torch.cat([' + arg('A') + ', ' + arg('B') + '], dim=sample_axis(' + arg('AXIS','-1') + '))';
    case 'graph_model': return 'GraphModule(inputs=' + arg('INPUTS') + ', outputs=' + arg('OUTPUTS') + ')';
    case 'three_way': return 'split(' + arg('DATASET') + ', validation=' + arg('VALIDATION','15') + ' / 100, test=' + arg('TEST','15') + ' / 100)';
    case 'metric_history': return arg('REPORT','report') + '[' + metric + ']';
    case 'best_epoch': return arg('REPORT','report') + '["best_epoch"]';
    case 'final_metric': return arg('REPORT','report') + '[' + metric + '][-1]';
    case 'layer_values': return 'layer_parameter(' + arg('MODEL') + ', ' + index() + ', ' + JSON.stringify(block.fields?.KEY ?? 'weights') + ')';
    case 'layer_activation': return 'layer_output(' + arg('MODEL') + ', ' + index() + ', ' + arg('X') + ')';
    case 'predict_head': return 'predict_heads(' + arg('MODEL') + ', ' + arg('X') + ')[' + index() + ']';
    case 'accuracy_head': return 'masked_accuracy(predict_heads(' + arg('MODEL') + ', ' + arg('X') + ')[' + index() + '].argmax(-1), ' + arg('Y') + ', ignore_index=-1)';
    case 'confusion_head': return 'confusion_matrix(' + arg('MODEL') + ', ' + arg('X') + ', ' + arg('Y') + ', output=' + index() + ')';
  }
}

export function optionPython(block: AstBlock, expr: Expr, options: string) {
  const arg = (key: string) => expr(pickBlock(block.inputs?.[key]));
  const monitor = JSON.stringify(block.fields?.MONITOR ?? 'val_loss');
  const mode = monitor.includes('acc') ? '"max"' : '"min"';
  const scheduler = options + '["scheduler"] = optim.lr_scheduler.';
  switch (block.type) {
    case 'gradflow_fit_smoothing': return options + '["label_smoothing"] = ' + arg('AMOUNT');
    case 'gradflow_fit_decay': return options + '["weight_decay"] = ' + arg('DECAY');
    case 'gradflow_fit_group_decay': return options + '.setdefault("layer_decay", {}).update(dict.fromkeys(range(' +
      arg('FIRST') + ' - 1, ' + arg('LAST') + '), ' + arg('DECAY') + '))';
    case 'gradflow_fit_warmup': return options + '["warmup"] = Warmup(mode=' + JSON.stringify(block.fields?.MODE ?? 'linear') +
      ', epochs=' + arg('EPOCHS') + ')';
    case 'gradflow_fit_onecycle': return options + '["scheduler"] = OneCycle(peak_lr=base_lr, epochs=' + arg('PERIOD') +
      ', peak_fraction=' + arg('PERCENT') + ' / 100)';
    case 'gradflow_fit_stage': return options + '.setdefault("stages", []).append(LRStage(' + JSON.stringify(block.fields?.MODE ?? 'cosine') +
      ', epochs=' + arg('EPOCHS') + ', factor=' + arg('FACTOR') + '))';
    case 'gradflow_fit_weight': return options + '.setdefault("loss_weights", {})[' + arg('INDEX') + ' - 1] = ' + arg('WEIGHT');
    case 'gradflow_fit_gradient': return options + '.update(clip_norm=' + arg('CLIP') + ', accumulation_steps=' + arg('ACCUMULATE') + ')';
    case 'gradflow_fit_group': return options + '.setdefault("layer_rates", {}).update(dict.fromkeys(range(' +
      arg('FIRST') + ' - 1, ' + arg('LAST') + '), ' + arg('SCALE') + '))';
    case 'gradflow_fit_validation': return options + '["validation_split"] = ' + arg('PERCENT') + ' / 100';
    case 'gradflow_fit_holdout': return options + '["validation"] = (' + arg('X') + ', ' + arg('Y') + ')';
    case 'gradflow_fit_stopping': return options + '["early_stopping"] = EarlyStopping(monitor=' + monitor + ', patience=' + arg('PATIENCE') +
      ', min_delta=' + arg('DELTA') + ', restore_best=' + (String(block.fields?.RESTORE).toUpperCase() === 'FALSE' ? 'False' : 'True') + ')';
    case 'gradflow_fit_checkpoint': return options + '["checkpoint"] = ModelCheckpoint(' + arg('FILE') + ', monitor=' + monitor + ', mode=' + mode + ')';
    case 'gradflow_fit_step': return scheduler + 'StepLR(optimizer, step_size=' + arg('PERIOD') + ', gamma=' + arg('FACTOR') + ')';
    case 'gradflow_fit_exponential': return scheduler + 'ExponentialLR(optimizer, gamma=' + arg('FACTOR') + ')';
    case 'gradflow_fit_plateau': return scheduler + 'ReduceLROnPlateau(optimizer, mode=' + mode + ', patience=' + arg('PERIOD') + ', factor=' + arg('FACTOR') + ', min_lr=' + arg('MINIMUM') + ')  # ' + monitor;
    case 'gradflow_fit_cosine': return scheduler + 'CosineAnnealingLR(optimizer, T_max=' + arg('PERIOD') + ', eta_min=' + arg('MINIMUM') + ')';
    default: return options + '.clear()';
  }
}
