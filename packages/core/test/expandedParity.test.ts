import { beforeAll, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import { EXAMPLES } from '../src/examples';
import { WorkspaceRunner, type WorkspaceState, type AstBlock } from '../src/interpreter';
import { child, readNetworks } from '../src/blueprint';
import { writeNetwork } from '../src/networkEdit';
import { checkNetwork, opKey } from '../src/networkCheck';
import { expandedNetwork } from '../src/expansion';
import { readModelWeights, installModelWeights, type ModelWeight } from '../src/engine';
import { probeModel, type ModelProbe } from '../src/probe';
import type { Model, Tensor } from '../src/ir';

beforeAll(async()=>{ await tf.setBackend('cpu');await tf.ready(); });

/** Pair weights by their actual graph role. All four attention projections
 * have the same shape, and order of traversal is not part of the contract. */
function matchSlots(original:Model, expanded:Model, before:ModelWeight[], after:ModelWeight[]){
  const a=original.graph!, b=expanded.graph!;
  const pairs=new Map<number,number>();
  const pairedLayers=new Map<number,number>();
  function match(i:number,sourceName:string,j:number,destName:string){
    const src=before.findIndex(w=>w.layer===i&&w.name===sourceName);
    const dst=after.findIndex(w=>w.layer===j&&w.name===destName);
    expect(src,'missing original '+i+' '+sourceName).toBeGreaterThanOrEqual(0);
    expect(dst,'missing expanded '+j+' '+destName).toBeGreaterThanOrEqual(0);
    expect(after[dst].shape).toEqual(before[src].shape);
    pairs.set(dst,src);
  }
  function linear(originalIndex:number,result:number,role=''){
    const [product,bias]=b.parents[result];
    expect(expanded.layers[result]).toMatchObject({type:'op_binary',op:'add'});
    expect(expanded.layers[product].type).toBe('op_matmul');
    const [input,matrix]=b.parents[product];
    match(originalIndex,role+'kernel',matrix,'matrix');
    match(originalIndex,role+'bias',bias,'bias');
    return input;
  }
  function walk(i:number,j:number):void{
    if(i<0){expect(j).toBe(i);return;}
    if(pairedLayers.has(i)){expect(pairedLayers.get(i)).toBe(j);return;}
    pairedLayers.set(i,j);
    const spec=original.layers[i],parents=a.parents[i];
    if(spec.type==='linear'){
      walk(parents[0],linear(i,j));return;
    }
    if(spec.type==='cls_token'){
      const [token,input]=b.parents[j];
      match(i,'tokens',token,'cls');
      walk(parents[0],input);return;
    }
    if(spec.type==='multihead_attention'){
      const joined=linear(i,j,'output_');
      expect(expanded.layers[joined].type).toBe('op_merge_heads');
      const [mixed]=b.parents[joined], [probs,v]=b.parents[mixed];
      const [scale]=b.parents[probs], [dot]=b.parents[scale];
      const [q,kt]=b.parents[dot], [k]=b.parents[kt];
      for(const [role,id] of [['query_',q],['key_',k],['value_',v]] as const){
        expect(expanded.layers[id]).toEqual({type:'op_split_heads',heads:spec.heads});
        walk(parents[0],linear(i,b.parents[id][0],role));
      }
      return;
    }
    expect(expanded.layers[j]).toEqual(spec);
    before.filter(w=>w.layer===i).forEach(w=>match(i,w.name,j,w.name));
    expect(b.parents[j]).toHaveLength(parents.length);
    parents.forEach((p,k)=>walk(p,b.parents[j][k]));
  }
  walk(a.outputs[0],b.outputs[0]);
  expect(pairs.size).toBe(after.length);
  expect(new Set(pairs.values()).size).toBe(before.length);
  return pairs;
}

function compare(a:ArrayLike<number>,b:ArrayLike<number>,tolerance=0.00002){
  expect(a.length).toBe(b.length);
  let largest=0;
  for(let i=0;i<a.length;i++)largest=Math.max(largest,Math.abs(a[i]-b[i])/(1+Math.abs(a[i])));
  expect(largest).toBeLessThan(tolerance);
}

it('preserves Mini ViT predictions and gradients through full module and operation expansion',async()=>{
  const baseline=tf.memory().numTensors;
  const state=EXAMPLES.find(e=>e.id==='mini-vit')!.workspace();
  // Run real data and optimizer blocks, keeping just one epoch to initialize both models.
  for(const start of state.blocks!.blocks!){
    for(let b:AstBlock|undefined=start;b;b=b.next?.block){
      if(b.type==='gradflow_train')child(b,'EPOCHS')!.fields={NUM:1};
    }
  }
  const [plan]=readNetworks(state);
  const expanded=expandedNetwork(state,plan,true);
  expect(expanded.nodes.some(n=>['module_call','module_repeat','multihead_attention','linear','cls_token'].includes(opKey(n)))).toBe(false);
  expect(checkNetwork(expanded).params).toBe(checkNetwork(plan).params);
  const rewritten=writeNetwork(state,expanded);
  const runners:WorkspaceRunner[]=[];
  async function run(s:WorkspaceState){
    const errors:string[]=[];
    const runner=new WorkspaceRunner(s,{onError:e=>errors.push(e.message)},{isStopped:()=>false,waitIfPaused:async()=>{}});
    runners.push(runner);
    await runner.run();
    expect(errors).toEqual([]);
    const vars=runner.context.globals;
    return {model:vars.get('model') as Model,x:vars.get('samples') as Tensor,y:vars.get('targets') as Tensor};
  }
  try{
    const {model:a,x,y}=await run(state),{model:b}=await run(rewritten);
    const before=await readModelWeights(a),after=await readModelWeights(b);
    const pairs=matchSlots(a,b,before,after);
    // Nonzero, deterministic and distinct values also exercise every bias and CLS.
    let seed=127;
    for(const slot of before)for(let k=0;k<slot.values.length;k++){
      seed=(Math.imul(seed,1664525)+1013904223)>>>0;
      slot.values[k]=(slot.name==='gamma'?1:0)+(seed/4294967296-.5)*.8;
    }
    after.forEach((slot,i)=>slot.values.set(before[pairs.get(i)!].values));
    installModelWeights(a,before);
    installModelWeights(b,after);
    const grad=(p:ModelProbe,w:ModelWeight)=>p.layers[w.layer].weights.find(v=>v.name===w.name)!.gradient!.data;
    for(const request of [{sample:1,unit:3},{sample:4,targets:y}]){
      const inspect=(m:Model)=>probeModel(m,x,{...request,gradients:true,imageGradient:0});
      const p=inspect(a),q=inspect(b);
      compare(p.outputs[0].data,q.outputs[0].data);
      if(p.loss!==undefined)expect(q.loss).toBeCloseTo(p.loss,5);
      expect(p.inputGradient!.data.some(v=>Math.abs(v)>1e-8)).toBe(true);
      compare(p.inputGradient!.data,q.inputGradient!.data);
      for(const [dst,src] of pairs)compare(grad(p,before[src]),grad(q,after[dst]));
      const distributions=(probe:ModelProbe)=>probe.layers.flatMap(l=>l.attention?[l.attention]:[]);
      const built=distributions(p),math=distributions(q);
      expect(math).toHaveLength(2);
      built.forEach((attention,i)=>compare(attention.data,math[i].data));
    }
  }finally{runners.forEach(r=>r.dispose());}
  expect(tf.memory().numTensors).toBe(baseline);
},30000);
