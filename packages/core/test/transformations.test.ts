import {beforeAll,describe,it,expect} from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import {createMathLayer, mathLayout, mathValue, type MathLayer} from '../src/mathLayers';
import {transforms, type Transform} from '../src/transformations';
import {makeNode} from '../src/networkEdit';
import {child} from '../src/blueprint';
beforeAll(async()=>{await tf.setBackend('cpu');await tf.ready();});
const run=(l:MathLayer,...x:tf.Tensor[])=>createMathLayer(l).apply(x) as tf.Tensor;
const array=(x:tf.Tensor)=>Array.from(x.dataSync());
describe('vision graph primitives',()=>{
  it('creates valid Blockly values from each Network operation',()=>{
    for(const id of Object.keys(transforms)){
      const {op}=makeNode(id);
      const spec=mathValue(op,(k,d)=>Number(child(op,k)?.fields?.NUM??d));
      expect(spec.type).toBe(id);
      expect(Object.keys(spec).length).toBe(1+Object.keys(op.fields??{}).length+Object.keys(op.inputs??{}).length);
    }
  });
  it('round trips attention heads and keeps the batch separate',()=>tf.tidy(()=>{
    const x=tf.reshape(tf.range(0,40),[2,5,4]);
    const split=(a:tf.Tensor)=>run({type:'op_split_heads',heads:2},a);
    expect(split(x).shape).toEqual([2,2,5,2]);
    const join=(a:tf.Tensor)=>run({type:'op_merge_heads'},split(a));
    expect(array(join(x))).toEqual(array(x));
    expect(array(tf.grad(a=>tf.sum(join(a)))(x))).toEqual(Array(40).fill(1));
    expect(()=>mathLayout({type:'op_split_heads',heads:3},[[5,4]])).toThrow(/divides/);
  }));
  it('moves, rolls, tiles, repeats, groups and extracts axes with accumulated gradients',()=>tf.tidy(()=>{
    const x=tf.tensor2d([[1,2,3]]);
    const op=(action:Extract<Transform,{type:'op_axis'}>['action'],v=x as tf.Tensor,index=1)=>
      run({type:'op_axis',action,count:2,axis:0,index},v);
    expect(array(op('reverse'))).toEqual([3,2,1]);
    expect(array(op('roll'))).toEqual([3,1,2]);
    expect(array(op('repeat'))).toEqual([1,1,2,2,3,3]);
    expect(array(op('tile'))).toEqual([1,2,3,1,2,3]);
    expect(array(op('part',op('tile')))).toEqual([1,2,3]);
    expect(array(op('unstack'))).toEqual([2]);
    const grid=op('split',op('repeat'));
    expect(grid.shape).toEqual([1,3,2]);
    expect(op('move',grid).shape).toEqual([1,2,3]);
    expect(array(op('merge',grid))).toEqual(array(op('repeat')));
    expect(array(tf.grad(a=>tf.sum(op('repeat',a)))(x))).toEqual([2,2,2]);
  }));
  it('computes pairwise scores, deterministic masks and derivatives',()=>tf.tidy(()=>{
    const x=tf.tensor3d([[[1,0],[0,2],[3,4]]]);
    for(const metric of ['dot','scaled','additive','distance','cosine'] as const){
      const f=(a:tf.Tensor)=>run({type:'op_similarity',metric},a,x);
      expect(f(x).shape).toEqual([1,3,3]);
      expect(array(tf.grad(a=>tf.sum(f(a)))(x)).every(Number.isFinite)).toBe(true);
      if(metric==='cosine')expect(array(f(x))[2]).toBeCloseTo(.6);
    }
    const mask=run({type:'op_pattern',pattern:'causal',size:1,rate:0,seed:1},x);
    expect(array(mask)).toEqual([1,0,1,1,1,1]);
    expect(array(run({type:'op_drop_path',drop:'path',rate:.8},x))).toEqual(array(x));
    const gain=createMathLayer({type:'op_gain',value:.5});
    expect(array(gain.apply(x) as tf.Tensor)).toEqual([.5,0,0,1,1.5,2]);
    gain.dispose();
  }));
  it('normalizes each selected feature axis without mixing samples',()=>tf.tidy(()=>{
    const x=tf.tensor2d([[3,4],[0,0]]);
    const r=run({type:'op_norm',norm:'l2',axis:-1},x);
    expect(array(r)[0]).toBeCloseTo(.6);
    expect(array(r).slice(2)).toEqual([0,0]);
    expect(array(run({type:'op_statistics',stat:'variance',axis:-1},x))).toEqual([.25,0]);
    expect(array(run({type:'op_unary',function:'clip',min:0,max:3,power:1},x))).toEqual([3,3,0,0]);
  }));
});
