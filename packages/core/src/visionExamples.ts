import { program } from './advancedExamples';
import type { ExampleInfo } from './examples';
import type { AstBlock } from './interpreter';

// These helpers only assemble ordinary Blockly blocks. A card has no privileged
// access to data or the execution engine, including the hand-built transformer.
function canvas(prefix: string, introduction: string) {
  const p = program(prefix);
  const { number: n, op, text, print, get, set, dense, workspace } = p;
  const code: AstBlock[] = [print(text(introduction))];
  const definitions: AstBlock[] = [];
  const ref = (x: string | AstBlock) => typeof x === 'string' ? get(x) : x;
  const group = (...names: string[]) => names.length === 1 ? get(names[0]) :
    names.length === 2 ? op('graph_pair', { A: get(names[0]), B: get(names[1]) }) : {
      id: op('group').id, type: 'lists_create_with', extraState: { itemCount: names.length },
      inputs: Object.fromEntries(names.map((s, i) => ['ADD' + i, { block: get(s) }])),
    };
  const emit = (...steps: AstBlock[]) => { code.push(...steps); };
  const assign = (name: string, value: AstBlock) => { emit(set(name, value)); return name; };
  const input = (name = 'image', shape = '8, 8, 1') => assign(name, op('graph_input', { SHAPE: text(shape) }));
  const apply = (LAYER: AstBlock, SOURCE: AstBlock) => op('graph_apply', { LAYER, SOURCE });
  const put = (name: string, layer: AstBlock, ...from: string[]) => assign(name, apply(layer, group(...from)));
  const add = (name: string, a: string, b: string) => assign(name, op('graph_merge', { A: get(a), B: get(b) }, { OP: 'add' }));
  const model = (inputs: string[], outputs: string[], name = 'model') =>
    assign(name, op('graph_model', { INPUTS: group(...inputs), OUTPUTS: group(...outputs) }));
  const two = () => ({ PH: n(2), PW: n(2) });
  const full = () => ({ HEIGHT: n(8), WIDTH: n(8), ...two() });
  const patchSize = () => op('dimension', { A: n(2), B: n(1) }, { NAME: 'Patch size', MODE: 'value' });
  const side = () => op('dimension', { A: n(8), B: patchSize() }, { NAME: 'Grid side', MODE: 'divide' });
  const patches = (linked = false) => op('patchify', {
    ...(linked ? { PH: patchSize(), PW: patchSize() } : two()), SY: n(0), SX: n(0),
  });
  const reconstruct = () => op('unpatchify', { ...full(), SY: n(0), SX: n(0) });
  const positions = (prefix = 0, linked = false) => op('learned_position_2d', {
    ROWS: linked ? side() : n(4), COLS: linked ? side() : n(4), PREFIX: n(prefix),
  });
  const conv = (filters = 8) => op('conv2d', { FILTERS: n(filters), KERNEL: n(3), STRIDE: n(1) }, { PADDING: 'same', BIAS: true });
  const predict = (x = 'samples', index = 1) => op('predict_head', { MODEL: get('model'), X: get(x), INDEX: n(index) });
  const heat = (title: string, data: string, labels?: string) => emit(op('visual_heatmap', {
    TITLE: text(title), MATRIX: op('pixel_map', {
      DATA: get(data), INDEX: n(1), ...(labels ? { LABELS: get(labels) } : {}),
    }, { MODE: labels ? 'errors' : 'map' }),
  }));
  const table = (title: string, matrix: string | AstBlock) => emit(op('visual_matrix', { TITLE: text(title), MATRIX: ref(matrix) }));
  const first = (name: string) => op('tensor_select', { TENSOR: get(name), AXIS: n(0), INDEX: n(0) });
  const digits = (test = false) => {
    assign('digits', op('image_digits'));
    const rows = (what: string, start: number, end: number) => op('tensor_slice', {
      TENSOR: op(what, { DATASET: get('digits') }), AXIS: n(0), START: n(start), END: n(end), STEP: n(1),
    });
    assign('samples', rows('features', 0, 30));
    assign('targets', rows('labels', 0, 30));
    if (test) {
      assign('test images', rows('features', 30, 50));
      assign('test classes', rows('labels', 30, 50));
    }
  };
  const shapes = (mode = 'images') => op('shape_pairs', { COUNT: n(12), SIZE: n(8), SEED: n(7) }, { MODE: mode });
  function train(epochs: number, loss = 'crossentropy', name = 'model', settings: AstBlock[] = []) {
    const ce = () => op('loss_crossentropy');
    const LOSS = loss === 'both' ? op('graph_pair', { A: ce(), B: ce() }) : op('loss_' + loss);
    emit(
      op('compile_network', { MODEL: get(name), OPTIMIZER: op('optimizer_adam', { LR: n(0.012) }), LOSS }),
      ...settings,
      op('train', { MODEL: get(name), X: get('samples'), Y: get('targets'), EPOCHS: n(epochs), BATCH: n(15) }),
    );
  }
  const score = (name = 'model', test = false) => {
    emit(print(text(name + (test ? ' · held-out accuracy on 20 digits' : ' · training accuracy on 30 digits'))),
      print(op('accuracy', { MODEL: get(name), X: get(test ? 'test images' : 'samples'), Y: get(test ? 'test classes' : 'targets') })),
      op('show_probs', { MODEL: get(name), X: get(test ? 'test images' : 'samples') }));
  };
  function encoder(source: string, length: number, repeats = 1) {
    // Inside the definition all ports except the residual branches are local.
    const port = () => op('module_port', {}, { INDEX: 1 });
    const blocks = [
      set('attention input', apply(op('layernorm'), port())),
      set('context', apply(op('multihead_attention', {
        HEADS: op('module_setting', { DEFAULT: n(2) }, { KEY: 'heads' }),
      }), get('attention input'))),
      set('attention skip', op('graph_merge', { A: port(), B: get('context') }, { OP: 'add' })),
      set('mlp input', apply(op('layernorm'), get('attention skip'))),
      set('hidden', apply(op('linear', { UNITS: op('module_setting', { DEFAULT: n(16) }, { KEY: 'hiddenWidth' }) }), get('mlp input'))),
      set('active', apply(op('gelu'), get('hidden'))),
      set('projected', apply(op('linear', { UNITS: op('module_width') }), get('active'))),
    ];
    blocks.forEach((s, i) => { if (blocks[i + 1]) s.next = { block: blocks[i + 1] }; });
    const NAME = 'Vision encoder';
    const definition = {
      ...op('module_define', {
        BODY: blocks[0], RESULT: op('graph_merge', { A: get('attention skip'), B: get('projected') }, { OP: 'add' }),
      }, { NAME, INPUTS: 1, OUTPUTS: 1, LABELS: 'tokens', RETURNS: 'encoded', DEFAULT_WIDTH: 0,
        DESCRIPTION: 'Pre-norm attention and a GELU MLP. Edit both residual paths inside.' }),
      x: 1050, y: 40, data: 'gf-module:' + JSON.stringify({ shapes: [[length, 8]] }),
    };
    definitions.push(definition);
    const block = repeats > 1 ? 'module_repeat' : 'module_call';
    return assign('encoded', op(block, { SOURCE: get(source), WIDTH: n(0), ...(repeats > 1 ? { TIMES: n(repeats) } : {}) },
      { NAME, WEIGHTS: 'own' }));
  }
  function finish() {
    const state = workspace(...code);
    state.blocks!.blocks!.push(...definitions);
    return state;
  }
  return { ...p, n, emit, assign, input, put, add, group, model, two, full, patches, reconstruct, positions, conv,
    predict, heat, table, first, digits, shapes, train, score, encoder, finish };
}

function patchExplorer() {
  const { op, input, assign, shapes, two, full, heat, table, first, get, put, patches, dense, reconstruct, model,
    train, predict, finish } = canvas('patchExplorer', 'Each row contains one 2 × 2 patch. Compare the exact round trip with a learned reconstruction.');
  assign('samples', shapes());
  assign('tokens', op('image_patches', { DATA: get('samples'), ...two() }));
  assign('targets', op('image_unpatches', { DATA: get('tokens'), ...full() }));
  heat('Original image', 'samples');
  table('16 patches × 4 pixels', first('tokens'));
  heat('Exact round trip', 'targets');
  input();
  put('regions', patches(), 'image');
  put('code', dense(3), 'regions');
  put('decode', dense(4), 'code');
  put('decoded pixels', op('sigmoid'), 'decode');
  put('reconstruction', reconstruct(), 'decoded pixels');
  model(['image'], ['reconstruction']);
  train(10, 'mse');
  assign('decoded images', predict());
  heat('Through a 3-value bottleneck', 'decoded images');
  return finish();
}

function patchEmbedding() {
  const { op, input, put, text, n, dense, digits, model, train, score, finish } =
    canvas('patchMath', 'Follow the axes from [8, 8, 1] through a 4 × 4 grid of 2 × 2 patches. The projection is a shared trainable matrix.');
  digits();
  input();
  put('split rows and columns', op('reshape', { SHAPE: text('4, 2, 4, 2, 1') }), 'image');
  put('group patches', op('op_permute', { ORDER: text('0, 2, 1, 3, 4') }), 'split rows and columns');
  put('tokens', op('reshape', { SHAPE: text('16, 4') }), 'group patches');
  const param = (NAME: string, shape: string, INIT: string) => op('op_parameter',
    { SHAPE: text(shape), SEED: n(12), VALUE: n(0) }, { NAME, INIT, TRAINABLE: true });
  put('matrix', param('projection', 'in, 8', 'xavier'), 'tokens');
  put('bias', param('bias', '8', 'zeros'), 'tokens');
  put('products', op('op_matmul'), 'tokens', 'matrix');
  put('embeddings', op('op_binary', {}, { OP: 'add' }), 'products', 'bias');
  put('features', op('flatten'), 'embeddings');
  put('scores', dense(10), 'features');
  model(['image'], ['scores']);
  train(8);
  score();
  return finish();
}

type Variant = 'mini' | 'hybrid' | 'explorer' | 'comparison';

function transformer(variant: Variant) {
  const introductions = {
    mini: 'Open Vision encoder to inspect two residuals. Change Repeats, then inspect the CLS token in Network.',
    hybrid: 'Use a convolution to find local shapes, then let 16 feature tokens attend to one another.',
    explorer: 'In Network → Activations, select MultiHeadAttention. Compare the CLS query with a patch and switch between four heads.',
    comparison: 'The CNN and ViT use the same 30 training examples and 20 separate test images. Change one model and compare the two held-out accuracies.',
  };
  const { op, input, put, n, get, dense, digits, model, train, score, positions, conv, encoder, patches, add, finish } =
    canvas('vision' + variant, introductions[variant]);
  const compare = variant === 'comparison';
  const pool = () => op('maxpool2d', { SIZE: n(2), STRIDE: n(2) }, { PADDING: 'valid' });
  digits(compare);
  if (compare) {
    input('cnn image');
    put('cnn filters', conv(), 'cnn image');
    put('cnn active', op('relu'), 'cnn filters');
    put('cnn pool', pool(), 'cnn active');
    put('cnn flat', op('flatten'), 'cnn pool');
    put('cnn scores', dense(10), 'cnn flat');
    model(['cnn image'], ['cnn scores'], 'CNN');
    train(10, 'crossentropy', 'CNN');
    score('CNN', true);
  }
  input();
  if (variant === 'hybrid') {
    put('filters', conv(), 'image');
    put('active features', op('relu'), 'filters');
    put('map', pool(), 'active features');
    put('vectors', op('grid_to_tokens'), 'map');
  } else {
    put('patches', patches(variant === 'mini'), 'image');
    put('vectors', dense(8), 'patches');
  }
  put('with CLS', op('cls_token'), 'vectors');
  put('positioned', positions(1, variant === 'mini'), 'with CLS');
  if (variant === 'explorer') {
    put('normalized', op('layernorm'), 'positioned');
    put('attention', op('multihead_attention', { HEADS: n(4) }), 'normalized');
    add('encoded', 'positioned', 'attention');
  } else encoder('positioned', 17, variant === 'mini' ? 2 : 1);
  put('final norm', op('layernorm'), 'encoded');
  put('summary', op('select_token', { INDEX: n(0) }), 'final norm');
  put('scores', dense(10), 'summary');
  model(['image'], ['scores']);
  train(variant === 'mini' ? 16 : 10, 'crossentropy', 'model', variant === 'mini' ? [
    op('fit_smoothing', { MODEL: get('model'), AMOUNT: n(0.05) }),
    op('fit_warmup', { MODEL: get('model'), EPOCHS: n(3) }),
  ] : []);
  score('model', compare);
  return finish();
}

function handBuilt(custom: boolean) {
  const { op, n, input, put, assign, get, add, text, patches, digits, model, train, score, finish } =
    canvas(custom ? 'cosine' : 'handViT', custom ?
      'Try a new similarity metric. Two heads combine cosine scores and learned spatial offsets before a local mask.' :
      'Inspect every matrix and bias. Two four-feature heads use Q × Kᵀ divided by √4 and multiply probabilities by V.');
  digits();
  input();
  let seed = 0;
  const parameter = (name: string, anchor: string, shape: string, INIT = 'xavier') =>
    put(name, op('op_parameter', { SHAPE: text(shape), SEED: n(++seed), VALUE: n(0) },
      { NAME: name, INIT, TRAINABLE: true }), anchor);
  const sum = (name: string, a: string, b: string) => put(name, op('op_binary', {}, { OP: 'add' }), a, b);
  function project(name: string, anchor: string, width = 8) {
    const w = parameter(name + 'W', anchor, 'in, ' + width);
    const b = parameter(name + 'B', anchor, String(width), 'zeros');
    const product = put(name + ' product', op('op_matmul'), anchor, w);
    return sum(name, product, b);
  }
  function normalize(name: string, x: string) {
    const normalized = put(name + ' normalized', op('op_norm', { AXIS: n(-1) }, { NORM: 'standardize' }), x);
    const gamma = parameter(name + 'Gamma', x, 'in', 'ones');
    const beta = parameter(name + 'Beta', x, 'in', 'zeros');
    const scaled = put(name + ' scaled', op('op_binary', {}, { OP: 'multiply' }), normalized, gamma);
    return sum(name, scaled, beta);
  }
  if (custom) put('patches', patches(), 'image');
  else {
    put('split axes', op('reshape', { SHAPE: text('4, 2, 4, 2, 1') }), 'image');
    put('reorder', op('op_permute', { ORDER: text('0, 2, 1, 3, 4') }), 'split axes');
    put('patches', op('reshape', { SHAPE: text('16, 4') }), 'reorder');
  }
  project('tokens', 'patches');
  if (!custom) {
    parameter('CLS', 'tokens', '1, in', 'normal');
    assign('all tokens', op('graph_concat', { A: get('CLS'), B: get('tokens'), AXIS: n(0) }));
  }
  const sequence = custom ? 'tokens' : 'all tokens';
  parameter('positions', sequence, (custom ? 16 : 17) + ', in', 'normal');
  sum('embedded', sequence, 'positions');
  normalize('first', 'embedded');
  for (const name of ['query', 'key', 'value']) {
    project(name, 'first');
    put(name + ' heads', op('op_split_heads', { HEADS: n(2) }), name);
  }
  if (custom) {
    put('similarities', op('op_similarity', {}, { METRIC: 'cosine' }), 'query heads', 'key heads');
    put('sharpen', op('op_scale', { FACTOR: n(3) }), 'similarities');
    put('scores', op('relative_bias', { ROWS: n(4), COLS: n(4), PREFIX: n(0) }), 'sharpen');
    put('neighbours', op('op_pattern', { SIZE: n(4), RATE: n(0.1), SEED: n(11) }, { PATTERN: 'local' }), 'scores');
    put('distribution', op('op_masked_softmax', {}, { CAUSAL: false }), 'scores', 'neighbours');
  } else {
    put('transposed keys', op('op_permute', { ORDER: text('0, 2, 1') }), 'key heads');
    put('products', op('op_matmul'), 'query heads', 'transposed keys');
    put('scores', op('op_scale', { FACTOR: n(0.5) }), 'products');
    put('distribution', op('op_softmax', { AXIS: n(-1) }), 'scores');
  }
  put('weighted', op('op_matmul'), 'distribution', 'value heads');
  put('mixed', op('op_merge_heads'), 'weighted');
  project('projection', 'mixed');
  add('attended', 'embedded', 'projection');
  normalize('second', 'attended');
  project('hidden', 'second', 16);
  put('active', op('gelu'), 'hidden');
  project('feedforward', 'active');
  add('residual', 'attended', 'feedforward');
  normalize('result', 'residual');
  if (custom) put('features', op('op_reduce', { AXIS: n(0) }, { OP: 'mean', KEEP: false }), 'result');
  else {
    put('first token', op('op_slice', { AXIS: n(0), START: n(0), SIZE: n(1) }), 'result');
    put('features', op('op_squeeze', { AXIS: n(0) }), 'first token');
  }
  project('classes', 'features', 10);
  model(['image'], ['classes']);
  train(10);
  score();
  return finish();
}

function mixer() {
  const { op, input, put, text, dense, add, patches, digits, model, train, score, finish } =
    canvas('mixer', 'Transpose to mix all patch locations per channel. Transpose back to mix channels within each patch.');
  digits();
  input();
  const transpose = () => op('op_permute', { ORDER: text('1, 0') });
  put('patches', patches(), 'image');
  put('tokens', dense(8), 'patches');
  put('first norm', op('layernorm'), 'tokens');
  put('per channel', transpose(), 'first norm');
  put('spatial hidden', dense(12), 'per channel');
  put('spatial active', op('gelu'), 'spatial hidden');
  put('spatial result', dense(16), 'spatial active');
  put('per token', transpose(), 'spatial result');
  add('spatial skip', 'tokens', 'per token');
  put('second norm', op('layernorm'), 'spatial skip');
  put('channel hidden', dense(16), 'second norm');
  put('channel active', op('gelu'), 'channel hidden');
  put('channel result', dense(8), 'channel active');
  add('channel skip', 'spatial skip', 'channel result');
  put('norm', op('layernorm'), 'channel skip');
  put('summary', op('globalavgpool1d'), 'norm');
  put('scores', dense(10), 'summary');
  model(['image'], ['scores']);
  train(10);
  score();
  return finish();
}

function swin() {
  const { digits, op, n, dense, input, put, add, two, model, train, score, finish } =
    canvas('swin', 'A shifted window connects neighbouring regions. Merge the 4 × 4 feature grid to 2 × 2 and attend again.');
  digits();
  input();
  put('patch grid', op('patch_merge', two()), 'image');
  put('project', dense(8), 'patch grid');
  function block(name: string, source: string, shift: number) {
    const normalized = put(name + ' pre norm', op('layernorm'), source);
    const windows = put(name + ' attention', op('window_attention', { ...two(), HEADS: n(2), SHIFT: n(shift) }), normalized);
    const local = add(name + ' skip', source, windows);
    const norm = put(name + ' post norm', op('layernorm'), local);
    const hidden = put(name + ' hidden', dense(16), norm);
    const active = put(name + ' gelu', op('gelu'), hidden);
    const projection = put(name + ' projection', dense(8), active);
    return add(name + ' tokens', local, projection);
  }
  const first = block('local', 'project', 0);
  const second = block('shifted', first, 1);
  put('coarse grid', op('patch_merge', two()), second);
  put('reduced width', dense(8), 'coarse grid');
  put('summary', op('globalavgpool2d'), block('coarse', 'reduced width', 0));
  put('scores', dense(10), 'summary');
  model(['image'], ['scores']);
  train(8);
  score();
  return finish();
}

function masked() {
  const { op, n, get, text, input, put, assign, group, full, two, dense, patches, positions, encoder, shapes, heat, model, train, predict, finish } =
    canvas('maskedVision', 'Keep four patches, encode them and put twelve mask tokens back in order. Only hidden pixels contribute to MSE.');
  const indices = (MODE: string) => op('patch_mask', { COUNT: n(16), BATCH: n(12), KEEP: n(4), SEED: n(42) }, { MODE });
  assign('original', shapes());
  assign('visible ids', indices('visible'));
  assign('restore ids', indices('restore'));
  assign('hidden mask', indices('mask'));
  assign('samples', group('original', 'visible ids', 'restore ids'));
  assign('pixels', op('image_patches', { DATA: get('original'), ...two() }));
  assign('targets', op('mask_numeric', { TARGETS: get('pixels'), MASK: get('hidden mask') }));
  input();
  input('visible', '4');
  input('order', '16');
  put('patches', patches(), 'image');
  put('projection', dense(8), 'patches');
  put('positioned', positions(), 'projection');
  put('gathered', op('op_gather', { AXIS: n(0) }), 'positioned', 'visible');
  encoder('gathered', 4);
  put('decoder input', dense(4), 'encoded');
  put('mask tokens', op('op_parameter', { SHAPE: n(4), SEED: n(7), VALUE: n(0) },
    { NAME: 'mask', INIT: 'normal', TRAINABLE: true }), 'decoder input');
  put('missing', op('op_broadcast', { SHAPE: text('12, in') }), 'mask tokens');
  assign('unordered', op('graph_concat', { A: get('decoder input'), B: get('missing'), AXIS: n(0) }));
  put('restored', op('op_gather', { AXIS: n(0) }), 'unordered', 'order');
  put('decoder positions', positions(), 'restored');
  put('decoded', op('multihead_attention', { HEADS: n(2) }), 'decoder positions');
  put('estimate', dense(4), 'decoded');
  put('values', op('sigmoid'), 'estimate');
  model(['image', 'visible', 'order'], ['values']);
  train(14, 'mse');
  assign('estimated', predict());
  const multiply = (data: string) => op('tensor_binary',
    { A: get(data), B: op('tensor_unsqueeze', { TENSOR: get('hidden mask'), AXIS: n(-1) }) }, { OP: 'mul' });
  const image = (name: string) => op('image_unpatches', { DATA: get(name), ...full() });
  assign('known', op('tensor_binary', { A: get('pixels'), B: multiply('pixels') }, { OP: 'sub' }));
  assign('completed', op('tensor_binary', { A: get('known'), B: multiply('estimated') }, { OP: 'add' }));
  assign('masked image', image('known'));
  assign('reconstruction', image('completed'));
  heat('Original image', 'original');
  heat('Only four visible patches', 'masked image');
  heat('Visible and reconstructed patches', 'reconstruction');
  return finish();
}

function segmentation(multi: boolean) {
  const { op, n, get, assign, tensor, group, input, put, patches, positions, dense, shapes, heat, model, train, predict,
    reconstruct, table, encoder, finish } = canvas(multi ? 'twoVision' : 'segmentVision', multi ?
    'Predict the shape class and label each pixel from the same encoder. Compare the loss weights for the two heads.' :
    'Each 2 × 2 patch predicts eight logits. Unpatchify restores two class scores at each pixel.');
  assign('samples', shapes());
  assign('masks', shapes('labels'));
  if (multi) assign('classes', tensor(Array.from({ length: 12 }, (_, i) => i % 2)));
  assign('targets', multi ? group('classes', 'masks') : get('masks'));
  input();
  put('patches', patches(), 'image');
  put('embedded', dense(8), 'patches');
  put('tokens', positions(), 'embedded');
  encoder('tokens', 16);
  if (multi) {
    put('pool', op('globalavgpool1d'), 'encoded');
    put('classification', dense(2), 'pool');
  }
  put('per patch scores', dense(8), 'encoded');
  put('segmentation', reconstruct(), 'per patch scores');
  model(['image'], multi ? ['classification', 'segmentation'] : ['segmentation']);
  train(16, multi ? 'both' : 'crossentropy', 'model',
    multi ? [op('fit_weight', { MODEL: get('model'), INDEX: n(2), WEIGHT: n(1.5) })] : []);
  if (multi) table('Square or circle', predict());
  assign('predictions', predict('samples', multi ? 2 : 1));
  heat('Image', 'samples');
  heat('Target', 'masks');
  heat('Prediction', 'predictions');
  heat('Errors', 'predictions', 'masks');
  return finish();
}

export const VISION_EXAMPLES: ExampleInfo[] = [
  { id: 'patch-explorer', name: 'Patch Explorer', blurb: 'Split an image into patches and learn a compact reconstruction.', workspace: patchExplorer },
  { id: 'patch-embedding', name: 'Patch Embedding from scratch', blurb: 'Rearrange image axes and project each patch with a matrix and bias.', workspace: patchEmbedding },
  { id: 'mini-vit', name: 'Mini Vision Transformer', blurb: 'Classify handwritten digits with a CLS token and two encoder blocks.', workspace: () => transformer('mini') },
  { id: 'vit-from-scratch', name: 'Vision Transformer from scratch', blurb: 'Trace both attention heads, projection weights and residual paths.', workspace: () => handBuilt(false) },
  { id: 'attention-explorer', name: 'Attention Explorer', blurb: 'Inspect how four heads connect digit patches and the class token.', workspace: () => transformer('explorer') },
  { id: 'cnn-transformer', name: 'CNN + Transformer', blurb: 'Feed local convolutional features to a Transformer encoder.', workspace: () => transformer('hybrid') },
  { id: 'mlp-mixer', name: 'MLP-Mixer', blurb: 'Mix spatial positions and channels with two separate MLPs.', workspace: mixer },
  { id: 'mini-swin', name: 'Mini Swin Transformer', blurb: 'Attend in shifted windows and merge patches into a coarser grid.', workspace: swin },
  { id: 'masked-autoencoder', name: 'Masked Autoencoder', blurb: 'Encode visible patches and estimate the missing pixels with masked MSE.', workspace: masked },
  { id: 'vit-segmentation', name: 'ViT Segmentation', blurb: 'Turn patch predictions into a class map for every pixel.', workspace: () => segmentation(false) },
  { id: 'custom-vision-attention', name: 'Custom Vision Attention', blurb: 'Combine cosine similarity, relative positions and a local mask.', workspace: () => handBuilt(true) },
  { id: 'architecture-comparison', name: 'Architecture Comparison', blurb: 'Compare a CNN and a ViT on the same held-out digits.', workspace: () => transformer('comparison') },
  { id: 'multi-task-vision', name: 'Multi-task Vision', blurb: 'Predict a shape category and a segmentation mask in one model.', workspace: () => segmentation(true) },
];
