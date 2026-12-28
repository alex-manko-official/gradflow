import { beforeAll, describe, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import type { LayersModel } from '@tensorflow/tfjs-layers';
import { addLayer, compileModel, disposeModel, newModel, readModelWeights, trainModel, weightSlots } from '../src/engine';
import { clearFrozen, isFrozen, setFrozen, validateFrozen } from '../src/freeze';
import { manualState, manualValue } from '../src/manual';
import { restoreModel, restoreWeights, serializeModel, serializeWeights } from '../src/modelFile';
import { fromNested } from '../src/tensor';
import type { Model, OptimizerName, Tensor, Value } from '../src/ir';

beforeAll(async () => { await tf.setBackend('cpu'); await tf.ready(); });

const x = fromNested([[1,1],[1,1]]), y = fromNested([3,3]);
const opts = { epochs:2, batchSize:1 };
function make(optimizer: OptimizerName = 'sgd') {
  const m = newModel();
  addLayer(m, { type:'linear', units:1 });
  return compileModel(m,optimizer,0.05,'mse');
}
const read = async (m: Model) => (await readModelWeights(m)).map(w => [...w.values]);
function write(m: Model, slot: number, values: number[]) {
  const v = weightSlots(m.native as LayersModel)[slot].variable;
  tf.tidy(() => { v.write(tf.tensor(values, v.shape as number[])); });
}
const op = (type: string, inputs: Record<string, Value>, fields: Record<string, unknown> = {}) =>
  manualValue({id:type,type:'gradflow_'+type,fields},(name, fallback) => inputs[name] ?? fallback);

describe('frozen individual parameters', () => {
  it.each(['sgd','adam','adamw','rmsprop'] as const)('locks flat positions throughout %s fit, resume and thaw', async optimizer => {
    const baseline = tf.memory().numTensors;
    const m = make(optimizer);
    const order: string[] = [];
    const hooks = {
      async beforeEpochReport(model: Model, epoch: number) {
        expect(model.status).toBe('trained');
        if (epoch === 0) {
          write(model,0,[1,0]);
          setFrozen(model,0,[0]);
        }
        const weights = await read(model);
        expect(weights[0][0]).toBe(1);
        order.push('snapshot ' + epoch);
      },
      onEpoch(epoch: number) { order.push('epoch ' + epoch); },
    };
    try {
      await trainModel(m,x,y,{...opts,...hooks});
      const trained = await read(m);
      expect(trained[0][1]).not.toBe(0);
      setFrozen(m,0,[1]);
      await trainModel(m,x,y,{...opts,...hooks,epochs:1,resume:true});
      const resumed = await read(m);
      expect(resumed[0]).toEqual(trained[0]);
      expect(resumed[1]).not.toEqual(trained[1]);
      expect(order).toEqual(['snapshot 0','snapshot 1','epoch 1','snapshot 2','epoch 2','snapshot 3','epoch 3']);
      setFrozen(m,0,[1],false);
      expect(isFrozen(m,0,1)).toBe(false);
      await trainModel(m,x,y,{...opts,epochs:1,resume:true});
      const thawed = await read(m);
      expect(thawed[0][0]).toBe(1);
      expect(thawed[0][1]).not.toBe(trained[0][1]);
    } finally { disposeModel(m); }
    expect(tf.memory().numTensors).toBe(baseline);
  });
  it('uses the frozen value for each mini-batch, not just at epoch boundaries', async () => {
    const m = make();
    setFrozen(m,0,[1]);
    setFrozen(m,1,[0]);
    try {
      await trainModel(m,x,y,{epochs:1,batchSize:1,
        beforeEpochReport(model, epoch) { if (!epoch) write(model,0,[0,0]); }});
      const weights = await read(m);
      // First SGD step is +.3. The second sees only that change and adds .27.
      expect(weights[0][0]).toBeCloseTo(0.57,6);
      expect(weights[0][1]).toBe(0);
      expect(weights[1][0]).toBe(0);
    } finally { disposeModel(m); }
  });
  it('blocks manual gradients, custom state updates and decoupled weight decay', async () => {
    const MODEL = make('adamw');
    const backward = () => op('backward',{MODEL,X:x,Y:y});
    try {
      backward();
      write(MODEL,0,[1,0]);
      setFrozen(MODEL,0,[0]);
      backward();
      const grad = op('parameter',{MODEL,INDEX:1},{KEY:'gradient'}) as Tensor;
      expect([...grad.data]).toEqual([0,-4]);
      op('optimizer_step',{MODEL});
      expect((await read(MODEL))[0][0]).toBe(1);
      backward();
      op('formula_step',{MODEL,LR:0.1,
        STATE:{kind:'formula',code:['grad',1,'add']},
        UPDATE:{kind:'formula',code:['weight','state','lr','mul','sub']},
      });
      const state = manualState(MODEL)!;
      expect(state.state![0][0]).toBe(0);
      expect(state.state![0][1]).not.toBe(0);
      expect((await read(MODEL))[0][0]).toBe(1);
      clearFrozen(MODEL);
      backward();
      op('optimizer_step',{MODEL});
      expect((await read(MODEL))[0][0]).not.toBe(1);
    } finally { disposeModel(MODEL); }
  });
  it('matches readModelWeights order for BatchNorm buffers and a later Dense layer', async () => {
    const m = newModel();
    addLayer(m,{type:'batchnorm'});
    addLayer(m,{type:'linear',units:1});
    compileModel(m,'sgd',0.01,'mse');
    setFrozen(m,2,[0]);
    setFrozen(m,4,[0]);
    try {
      await trainModel(m,fromNested([[1,1],[3,3]]),fromNested([1,4]),{epochs:2,batchSize:2,
        beforeEpochReport(model,epoch) { if (!epoch) write(model,4,[1,0]); } });
      const slots = await readModelWeights(m);
      expect(slots[2].name).toBe('moving_mean');
      expect(slots[2].values[0]).toBe(0);
      expect(slots[2].values[1]).toBeGreaterThan(0);
      expect(slots[4].values[0]).toBe(1);
      expect(slots[4].values[1]).not.toBe(0);
    } finally { disposeModel(m); }
  });
  it('shares a mask across reused graph branches and retains it in a portable snapshot', async () => {
    const baseline = tf.memory().numTensors;
    const m = newModel();
    addLayer(m,{type:'linear',units:1});
    addLayer(m,{type:'linear',units:1});
    addLayer(m,{type:'merge',op:'add',axis:-1});
    m.graph = {inputs:[[2],[2]],parents:[[-1],[-2],[0,1]],outputs:[2]};
    m.weightGroups = ['tied','tied',null];
    compileModel(m,'adam',0.01,'mse');
    setFrozen(m,0,[0]);
    let other;
    try {
      await trainModel(m,[x,x],y,{...opts,beforeEpochReport(model,epoch){if (!epoch) write(model,0,[1,0]);}});
      expect((await read(m)).length).toBe(2);
      other = await restoreModel(await serializeModel(m));
      expect(other.frozen).toEqual({'0':[0]});
      await trainModel(other,[x,x],y,{...opts,resume:true});
      expect((await read(other))[0][0]).toBe(1);
      expect((await read(other))[0][1]).not.toBe(0);
    } finally { disposeModel(m); if (other) disposeModel(other); }
    expect(tf.memory().numTensors).toBe(baseline);
  });
  it('rejects invalid slots, indices and malformed model files without leaking tensors', async () => {
    const before = tf.memory().numTensors;
    const model = make(), target = make();
    try {
      await trainModel(model,x,y,opts);
      setFrozen(model,0,[1,1]);
      expect(() => setFrozen(model,0,[2])).toThrow(/outside/);
      expect(() => setFrozen(model,-1,[0])).toThrow();
      expect(() => setFrozen(model,1,[0.5])).toThrow();
      expect(model.frozen).toEqual({'0':[1]});
      const raw = JSON.parse(await serializeModel(model));
      for (const frozen of [null, [], {}, {'01':'AQ=='},{999:'AQ=='},{0:'!!!='},{0:'gA=='},{0:'AA=='}]) {
        await expect(restoreModel(JSON.stringify({...raw,frozen}))).rejects.toThrow(/frozen/);
      }
      setFrozen(target,1,[0]);
      await restoreWeights(target,await serializeWeights(model));
      expect(target.frozen).toEqual({'1':[0]});
      target.frozen = {'0':[0,0]};
      expect(() => validateFrozen(target)).toThrow(/Repeated/);
    } finally { disposeModel(model); disposeModel(target); }
    expect(tf.memory().numTensors).toBe(before);
  });
});
