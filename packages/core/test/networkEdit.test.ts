import { expect, it, beforeAll } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import { EXAMPLES, irisExample, xorExample, residualExample, twoInputsExample, dynamicNetworkExample } from '../src/examples';
import { autoSource, child, readNetworks, blockScalar, setArg, stack } from '../src/blueprint';
import { checkNetwork, observedNetwork } from '../src/networkCheck';
import { architectureChart } from '../src/visuals';
import { insertNode, makeNode, writeNetwork, starterNetwork } from '../src/networkEdit';
import { WorkspaceRunner, type WorkspaceState } from '../src/interpreter';
import { type Model, type GradflowError } from '../src/ir';
import { autoValue } from '../src/auto';
import { loadIris } from '../src/datasets';
import { fromNested } from '../src/tensor';
import { inspectModel } from '../src/network';

beforeAll(async()=>{ await tf.setBackend('cpu'); await tf.ready(); });
async function train(state:WorkspaceState, count:number) {
  const before=tf.memory().numTensors;
  let error: GradflowError|undefined;
  const runner=new WorkspaceRunner(state,{onError:e=>{error=e;}},{isStopped:()=>false,waitIfPaused:async()=>{}});
  try {
    await runner.run();
    expect(error,error?.message).toBeUndefined();
    const model=runner.context.globals.get('model') as Model;
    expect(model.status).toBe('trained');
    expect(inspectModel(model).layers).toHaveLength(count);
  } finally {runner.dispose();}
  expect(tf.memory().numTensors).toBe(before);
}
it('detects an invalid residual path before execution and keeps the original unmodified',()=>{
  const state=residualExample();
  const original=structuredClone(state);
  const [plan]=readNetworks(state);
  expect(plan.locked).toBeUndefined();
  expect(checkNetwork(plan).params).toBe(62);
  const n=plan.nodes.find(n=>n.caption==='projection')!;
  n.op=setArg(n.op,'UNITS',blockScalar(3,'bad-width'));
  expect(checkNetwork(plan).problems[0].message).toMatch(/branches/);
  expect(()=>writeNetwork(state,plan)).toThrow(/branches/);
  expect(state).toEqual(original);
});
it('checks all example declarations without requesting input or fitting a network',()=>{
  for(const entry of EXAMPLES){
    const plans=readNetworks(entry.workspace());
    for(const plan of plans) if(!plan.locked) expect(checkNetwork(plan).problems,entry.name).toEqual([]);
  }
});
it('keeps loop-built networks in Blocks and inspects a concrete run at the chosen depth',async()=>{
  const state=dynamicNetworkExample();
  const [plan]=readNetworks(state);
  expect(plan.requiresRun).toBe(true);
  expect(()=>writeNetwork(state,plan)).toThrow();
  const runner=new WorkspaceRunner(state,{onInput:async()=>2,onError:err=>{throw err;}},
    {isStopped:()=>false,waitIfPaused:async()=>{}});
  try {
    await runner.run();
    const model=runner.context.globals.get('model') as Model;
    const snapshot=observedNetwork(architectureChart(model),0,state);
    expect(snapshot.nodes).toHaveLength(6);
    expect(checkNetwork(snapshot).params).toBe(36+156+26);
    expect(()=>writeNetwork(state,snapshot)).toThrow();
  } finally {runner.dispose();}
});
it('infers shapes, class counts, regression width and head counts',()=>{
  const auto=(mode:string)=>({id:'auto',type:'gradflow_auto_size',fields:{MODE:mode}});
  expect(autoValue({id:'i',type:'gradflow_auto_shape'},loadIris())).toEqual([4]);
  expect(autoValue(auto('output'),loadIris())).toBe(3);
  expect(autoValue(auto('regression'),fromNested([[3,4]]))).toBe(2);
  expect(autoValue(auto('classes'),fromNested([0,2,1]))).toBe(3);
  expect(autoValue(auto('heads'),fromNested([[2,2,3,4,0,1]]))).toBe(2);
  expect(()=>autoValue(auto('binary'),loadIris())).toThrow(/two classes/);
});
it('creates and trains a first model entirely from a diagram',async()=>{
  const plan=starterNetwork({},'Iris');
  expect(checkNetwork(plan).params).toBe(67);
  const state=writeNetwork({},plan);
  const restored=readNetworks(state)[0];
  expect(restored.locked).toBeUndefined();
  expect(checkNetwork(restored).params).toBe(67);
  await train(state,3);
});
it('converts an add-layer chain to a residual graph, preserving training and evaluation',async()=>{
  const state=xorExample();
  const plan=readNetworks(state)[0];
  const merge=makeNode('graph_merge',plan.outputs[0]);
  merge.parents[1]=plan.nodes[0].id;
  const updated=writeNetwork(state,insertNode(plan,merge));
  const graph=readNetworks(updated)[0];
  expect(graph.kind).toBe('graph');
  expect(graph.nodes.at(-1)?.parents).toContain(graph.nodes[0].id);
  expect(stack(updated.blocks!.blocks![0]).at(-1)).toEqual(stack(state.blocks!.blocks![0]).at(-1));
  await train(updated,4);
});
it('keeps sequential networks linear and preserves other blocks',async()=>{
  const state=irisExample(), plan=readNetworks(state)[0];
  const after=insertNode(plan,makeNode('dropout',plan.nodes[1].id));
  const updated=writeNetwork(state,after);
  expect(readNetworks(updated)[0].kind).toBe('chain');
  await train(updated,5);
});
it('retains the input and output order and losses of a multi-output program',async()=>{
  const state=twoInputsExample(), plan=readNetworks(state)[0];
  expect(autoSource(plan,false,0)).not.toEqual(autoSource(plan,false,1));
  expect(autoSource(plan,true,0)).toBeUndefined();
  expect(autoSource(plan,true,1)?.type).toBe('variables_get');
  const saved=writeNetwork(state,plan);
  const after=readNetworks(saved)[0];
  expect(after.losses).toEqual(['mse','crossentropy']);
  expect(after.outputs.map(id=>after.nodes.find(n=>n.id===id)?.caption)).toEqual(['total','different']);
  await train(saved,5);
});
it('keeps an interleaved stack read-only and refuses to overwrite a program with a cycle',()=>{
  const s=xorExample(), seq=stack(s.blocks!.blocks![0]);
  seq[3].next={block:{type:'gradflow_show',id:'extra',next:seq[3].next}};
  expect(readNetworks(s)[0].locked).toBeTruthy();
  const plan=readNetworks(residualExample())[0];
  plan.nodes[1].parents=[plan.outputs[0]];
  expect(checkNetwork(plan).problems.some(p=>/cycle/.test(p.message))).toBe(true);
});
