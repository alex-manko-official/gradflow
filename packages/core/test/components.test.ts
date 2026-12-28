import { beforeAll, describe, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import type * as tfl from '@tensorflow/tfjs-layers';
import { COMPONENT_EXAMPLES } from '../src/componentExamples';
import { weightLinks } from '../src/components';
import { WorkspaceRunner, type AstBlock } from '../src/interpreter';
import { GradflowError, type LayerGroup, type Model } from '../src/ir';
import { workspaceToPython } from '../src/python';
import { restoreModel, restoreWeights, serializeModel, serializeWeights } from '../src/modelFile';
import { loadXor } from '../src/datasets';
import { inspectModel } from '../src/network';
import { networkLayers } from '../src/nativeNetwork';
import { addLayer, compileModel, disposeModel, featuresTensor, labelsTensor, newModel, probabilities, readModelWeights, trainModel } from '../src/engine';

beforeAll(async () => { await tf.setBackend('cpu'); await tf.ready(); });
const control = { waitIfPaused: async () => {}, isStopped: () => false };
let count = 0;
const block = (type: string, inputs: Record<string, AstBlock> = {}, fields: Record<string, unknown> = {}): AstBlock => ({
  type, id: 'component-' + ++count, fields, inputs: Object.fromEntries(Object.entries(inputs).map(([k, b]) => [k, { block: b }])),
});
const num = (NUM: number) => block('math_number', {}, { NUM });
const width = () => block('gradflow_component_width');
const dense = (UNITS: AstBlock) => block('gradflow_linear', { UNITS });
const call = (NAME: string, WIDTH: AstBlock = num(8), shared = false) =>
  block('gradflow_component', { WIDTH }, { NAME, WEIGHTS: shared ? 'shared' : 'own' });
const define = (NAME: string, ...layers: AstBlock[]) => block('gradflow_component_define',
  Object.fromEntries(layers.map((l, i) => ['LAYER' + i, l])), { NAME, COUNT: layers.length });
const interpreter = (...blocks: AstBlock[]) => new WorkspaceRunner({ blocks: { blocks } }, {}, control);
const x = featuresTensor(loadXor()), y = labelsTensor(loadXor());
const opts = { epochs: 2, batchSize: 4 };

describe('reusable components', () => {
  it('resolves nested widths in the correct definition and keeps the originating block IDs', () => {
    const layer = dense(width());
    const outer = dense(width());
    const runner = interpreter(define('Inner', layer, block('gradflow_relu')), define('Outer', call('Inner', num(3)), outer));
    const component = runner.evalBlock(call('Outer', num(5))) as LayerGroup;
    expect(component.layers).toEqual([
      { type: 'linear', units: 3 }, { type: 'activation', name: 'relu' }, { type: 'linear', units: 5 },
    ]);
    expect(component.layerIds[0]).toBe(layer.id);
    expect(component.layerIds[2]).toBe(outer.id);
    expect(component.weightGroups).toEqual([null, null, null]);
    expect(() => runner.evalBlock(width())).toThrow(/inside a component/);
  });

  it('rejects invalid names, empty slots, wrong widths and recursive definitions', () => {
    const valid = define('One', dense(width()));
    expect(() => interpreter(valid).evalBlock(call('Missing'))).toThrow(/not defined/);
    expect(() => interpreter(valid, valid).evalBlock(call('One'))).toThrow(/Two components/);
    expect(() => interpreter(valid).evalBlock(call('One', num(1.2)))).toThrow(/whole component width/);
    expect(() => interpreter(define('Cycle', call('Cycle'))).evalBlock(call('Cycle'))).toThrow(/themselves/);
    expect(() => interpreter(define('No layer', num(10))).evalBlock(call('No layer'))).toThrow(/slot 1/);
  });

  it('shares one TF layer in sequential calls, saves it once and releases every variable', async () => {
    const before = tf.memory().numTensors;
    const runner = interpreter(define('Repeated', dense(width()), block('gradflow_tanh')));
    const component = runner.evalBlock(call('Repeated', num(2), true));
    const make = () => {
      const m = newModel();
      addLayer(m, component);
      addLayer(m, component);
      addLayer(m, { type: 'linear', units: 2 });
      return compileModel(m, 'adam', 0.02, 'crossentropy');
    };
    const source = make(), target = make();
    try {
      await trainModel(source, x, y, opts);
      const built = networkLayers(source.native as tfl.LayersModel);
      expect(built[0]).toBe(built[2]);
      expect((await readModelWeights(source)).map(w => w.layer)).toEqual([0, 0, 4, 4]);
      expect(inspectModel(source).params).toBe(12);
      const file = await serializeWeights(source);
      await restoreWeights(target, file);
      expect(probabilities(target, x)).toEqual(probabilities(source, x));
      const data = JSON.parse(file);
      expect(data.weightLinks).toEqual([0, 1, 0, 1, null]);
      data.weightLinks[0] = 9;
      await expect(restoreWeights(target, JSON.stringify(data))).rejects.toThrow(/shared weight references/);
      expect(probabilities(target, x)).toEqual(probabilities(source, x));
      const separate = make();
      separate.weightGroups = undefined;
      await expect(restoreWeights(separate, file)).rejects.toThrow(/Shared weight connections/);
    } finally { disposeModel(source); disposeModel(target); }
    expect(tf.memory().numTensors).toBe(before);
  });

  it('rejects shared calls with different input shapes before allocating weights', async () => {
    const before = tf.memory().numTensors;
    const component = interpreter(define('Repeat', dense(width()))).evalBlock(call('Repeat', num(3), true));
    const m = newModel();
    addLayer(m, component);
    addLayer(m, component);
    addLayer(m, { type: 'linear', units: 2 });
    compileModel(m, 'adam', 0.02, 'crossentropy');
    await expect(trainModel(m, x, y, opts)).rejects.toThrow(/cannot share weights/);
    expect(tf.memory().numTensors).toBe(before);
  });

  it.each(COMPONENT_EXAMPLES)('trains and reloads $id without losing the connections', async example => {
    const before = tf.memory().numTensors;
    const errors: GradflowError[] = [];
    let model: Model | undefined;
    const runner = new WorkspaceRunner(example.workspace(), {
      onVariables: values => { model = values.get('model') as Model; },
      onError: error => errors.push(error),
    }, control);
    let restored: Model | undefined;
    try {
      await runner.run();
      expect(errors).toEqual([]);
      expect(model?.status).toBe('trained');
      const shared = example.id === 'shared-encoder';
      expect(inspectModel(model!).params).toBe(shared ? 58 : 70);
      const code = workspaceToPython(example.workspace());
      expect(code).toContain('nn.LazyLinear(width)');
      expect(code).toContain('component_Encoder(8, shared=' + (shared ? 'True' : 'False'));
      restored = await restoreModel(await serializeModel(model!));
      expect(weightLinks(restored)).toEqual(weightLinks(model!));
      expect(probabilities(restored, x)).toEqual(probabilities(model!, x));
      if (shared) {
        const built = networkLayers(restored.native as tfl.LayersModel);
        expect(built[0]).toBe(built[3]);
        expect(inspectModel(restored).layers[3].name).toContain('shared #1');
        const epochs = restored.trainedEpoch!;
        await trainModel(restored, x, y, { ...opts, resume: true });
        expect(restored.trainedEpoch).toBe(epochs + opts.epochs);
        expect(networkLayers(restored.native as tfl.LayersModel)[3]).toBe(built[0]);
      }
    } finally {
      if (restored) disposeModel(restored);
      runner.dispose();
    }
    expect(tf.memory().numTensors).toBe(before);
  });
});
