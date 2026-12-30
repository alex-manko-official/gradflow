import { EXAMPLES, pickBlock, type AstBlock } from '@eidovel/core';
import { COLORS } from './theme';

export const topics = {
  Basics: COLORS.accent,
  Networks: COLORS.model,
  Vision: COLORS.dataset,
  Sequences: COLORS.data,
  Training: COLORS.training,
  'Data & plots': COLORS.control,
  'Competitions': COLORS.evaluate,
} as const;
export type Topic = keyof typeof topics;

// The order of the library is independent of the order used for example files.
const guide: [string, Topic, string][] = [
  ['xor', 'Basics', 'Learn XOR with two inputs and one hidden layer.'],
  ['iris', 'Basics', 'Classify three iris species from flower measurements.'],
  ['digits-cnn', 'Vision', 'Read handwritten digits from 8 × 8 pixel images.'],
  ['titanic','Competitions','Blend two classifiers and check passenger IDs on a small synthetic dataset.'],
  ['house-prices','Competitions','Score a price model with RMSLE and export predictions in template order.'],
  ['customer-groups','Competitions','Find groups in unlabeled data using K-means and compare their sizes.'],
  ['spaceship','Competitions','Keep travel groups together across folds and predict True or False.'],
  ['digit-submission','Competitions','Predict 8 × 8 patterns and generate image IDs from row positions.'],
  ['neural-submission','Competitions','Build a custom network in Blocks, check a held-out fold and export its predictions.'],
  ['photo-submission','Competitions','Predict the probability of a leaf from synthetic color features.'],
  ['regression', 'Basics', 'Fit a straight line to six points using mean squared error.'],
  ['mini-transformer', 'Sequences', 'Train a small language model to generate text one character at a time.'],
  ['mini-vit', 'Vision', 'Classify digits with a CLS token and two Transformer encoders.'],
  ['autoencoder', 'Networks', 'Compress four features into two and reconstruct the input.'],
  ['overfitting', 'Training', 'Compare training and validation loss to decide when to stop.'],
  ['mini-unet', 'Vision', 'Segment circles and squares with a skip connection.'],
  ['patch-explorer', 'Vision', 'Compare a perfect patch round trip with a learned reconstruction.'],
  ['attention-explorer', 'Vision', 'Compare four attention heads on the same handwritten digit.'],
  ['time-series', 'Sequences', 'Predict the next point in a repeating wave with an LSTM.'],
  ['dense-from-scratch', 'Networks', 'Build a dense layer with a weight matrix, a bias and basic math.'],
  ['plot-gallery', 'Data & plots', 'Explore seven views of two small datasets.'],
  ['multi-task', 'Networks', 'Teach one network to add two bits and tell whether they differ.'],
  ['custom-attention', 'Sequences', 'Build attention from projections, dot products and a mask.'],
  ['patch-embedding', 'Vision', 'Split image axes and project each patch with a matrix and bias.'],
  ['vit-from-scratch', 'Vision', 'Trace two heads, explicit parameters, scaling and residual paths.'],
  ['cnn-transformer', 'Vision', 'Turn convolutional features into tokens for a Transformer.'],
  ['mlp-mixer', 'Vision', 'Mix spatial positions and channels with two separate MLPs.'],
  ['mini-swin', 'Vision', 'Connect shifted windows and merge the grid into larger patches.'],
  ['masked-autoencoder', 'Vision', 'Reconstruct hidden patches and score only the missing pixels.'],
  ['vit-segmentation', 'Vision', 'Turn Transformer outputs into a label at every image pixel.'],
  ['custom-vision-attention', 'Vision', 'Combine cosine similarity, relative positions and a local mask.'],
  ['architecture-comparison', 'Vision', 'Compare a CNN and a ViT on the same held-out digits.'],
  ['multi-task-vision', 'Vision', 'Predict a shape category and a segmentation mask in one model.'],
  ['residual-module', 'Networks', 'Reuse a gated residual branch and try sharing its weights.'],
  ['custom-rnn', 'Sequences', 'Design a recurrent cell and follow its memory over three steps.'],
  ['hand-weights', 'Basics', 'Set two weights by hand to make a neuron subtract.'],
  ['csv-workshop', 'Data & plots', 'Fill missing values, standardize a column and encode categories.'],
  ['image-classifier', 'Vision', 'Label your own photos and train a small image classifier.'],
  ['rate', 'Training', 'Compare a cosine learning rate schedule with the loss curve.'],
  ['text-classification', 'Sequences', 'Turn reviews into tokens and classify a new phrase with a GRU.'],
  ['interactive', 'Basics', 'Enter two bits in Terminal and test the trained model.'],
  ['residual', 'Networks', 'Combine a short path with a longer branch using addition.'],
  ['tensor-math', 'Data & plots', 'Reshape a matrix and multiply it by its transpose.'],
  ['attention-demo', 'Sequences', 'Use two attention heads to distinguish reversed sequences.'],
  ['manual-training', 'Training', 'Inspect a gradient and update the weights with momentum.'],
  ['shared-encoder', 'Networks', 'Process two views of an input with the same encoder.'],
  ['live-curves', 'Data & plots', 'Plot two points at each step and watch the curves meet.'],
  ['encoder-decoder', 'Sequences', 'Use cross-attention to read a bit at a chosen position.'],
  ['summary', 'Basics', 'Enter numbers and return their count and sum in a dictionary.'],
  ['inside', 'Networks', 'Inspect hidden activations and the distribution of weights.'],
  ['resume', 'Training', 'Load a checkpoint at epoch four and train for six more epochs.'],
  ['masked-attention', 'Sequences', 'Mask padding and future tokens in variable-length sequences.'],
  ['two-inputs', 'Networks', 'Connect two input branches and give each output its own loss.'],
  ['save-reload', 'Training', 'Save a trained model and compare predictions after reloading.'],
  ['component-stack', 'Networks', 'Reuse a Dense and ReLU group with independent weights.'],
  ['dynamic-network', 'Networks', 'Choose the depth in Terminal and build layers in a loop.'],
  ['starter', 'Basics', 'Start with a single event and add your own blocks.'],
];

function countBlocks(block: AstBlock): number {
  let total = 1;
  for (const input of Object.values(block.inputs ?? {})) {
    const child = pickBlock(input);
    if (child) total += countBlocks(child);
  }
  if (block.next) total += countBlocks(block.next.block);
  return total;
}

const entries = new Map(guide.map(([id, topic, summary], rank) => [id, { topic, summary, rank }]));
export function buildCatalog() {
  return EXAMPLES.map((example) => {
    const { id, name, blurb } = example;
    const { topic, summary, rank } = entries.get(id) ?? {
      topic: 'Basics' as const,
      summary: blurb,
      rank: guide.length,
    };
    const title = id === 'two-inputs' ? 'Two inputs, two outputs' : name.split(' · ')[0];
    const blocks = (example.workspace().blocks?.blocks ?? []).reduce((n, b) => n + countBlocks(b), 0);
    const keywords = [name, blurb, summary, topic, id].join(' ').toLowerCase();
    return { id, title, topic, summary, rank, blocks, keywords };
  }).sort((a, b) => a.rank - b.rank);
}
