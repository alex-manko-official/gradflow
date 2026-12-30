import { expect, it, beforeAll } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import { EXAMPLES } from '../src/examples';
import { makeOp, setArg, readNetworks } from '../src/blueprint';
import { checkNetwork, opKey } from '../src/networkCheck';
import { writeNetwork } from '../src/networkEdit';
import { testModule } from '../src/moduleTest';
import { moduleHints } from '../src/modulePlan';
import { sampleDefinition, expandModule, extractModule, updateModule } from '../src/moduleEdit';
import { modulePlan } from '../src/modulePlan';
import { WorkspaceRunner } from '../src/interpreter';
import { type Model } from '../src/ir';
import { exportModule } from '../src/moduleFile';

beforeAll(async()=>{await tf.setBackend('cpu');await tf.ready();});
// These eight diagrams have a connected network that can be isolated for a module probe.
const probeExamples = ['cnn-transformer','mlp-mixer','mini-swin','masked-autoencoder','vit-segmentation',
  'custom-vision-attention','architecture-comparison','multi-task-vision'].map(id=>EXAMPLES.find(e=>e.id===id)!);
it.each(probeExamples)('edits and verifies $name without evaluating the program',({workspace})=>{
  const state=workspace();
  const [plan]=readNetworks(state);
  expect(plan.locked).toBeUndefined();
  const report=checkNetwork(plan);
  expect(report.problems).toEqual([]);
  expect(report.params).toBeGreaterThan(0);
  const [again]=readNetworks(writeNetwork(state,plan));
  expect(again.locked).toBeUndefined();
  expect(checkNetwork(again).params).toEqual(report.params);
});
it.each(['autoencoder','multi-task'])('folds, edits, unfolds and runs %s',async id=>{
  const state=EXAMPLES.find(e=>e.id===id)!.workspace();
  const [plan]=readNetworks(state);
  const params=checkNetwork(plan).params;
  const ids=id==='multi-task'?plan.outputs:plan.nodes.slice(1,3).map(n=>n.id);
  const next=extractModule(state,plan,ids,'Bottleneck');
  const [folded]=readNetworks(next);
  expect(folded.locked).toBeUndefined();
  expect(checkNetwork(folded).params).toEqual(params);
  expect(JSON.parse(exportModule(next,'Bottleneck')).name).toBe('Bottleneck');
  const sub=modulePlan(next,'Bottleneck',[[id==='multi-task'?10:4]]);
  const revised=updateModule(next,sub);
  const [updated]=readNetworks(revised);
  const call=updated.nodes.find(n=>opKey(n)==='module_call')!;
  const flat=expandModule(revised,updated,call.id);
  expect(checkNetwork(flat).params).toEqual(params);
  for(const program of [next,revised,writeNetwork(revised,flat)]){
    const errors:string[]=[];
    const runner=new WorkspaceRunner(program,{onError:e=>errors.push(e.message)},{isStopped:()=>false,waitIfPaused:async()=>{}});
    try{
      await runner.run();
      expect(errors).toEqual([]);
      expect((runner.context.globals.get('model') as Model).status).toBe('trained');
    }finally{runner.dispose();}
  }
},30000);

it('retains the identity at zero residual strength and counts shared weights once',async()=>{
  const state=EXAMPLES.find(e=>e.id==='residual-module')!.workspace();
  const values=Array.from({length:16},(_,i)=>i/16);
  const x=await testModule(state,'Residual',[[16]],0,[values],{strength:0});
  expect(x.params).toBe(544);
  expect(x.values[0]).toEqual(values);
  const [plan]=readNetworks(state);
  const src=plan.nodes[0];
  const call=plan.nodes.find(n=>opKey(n)==='module_call')!;
  src.op=setArg(src.op,'SHAPE',{type:'math_number',id:'w',fields:{NUM:16}});
  call.parents=[src.id];
  call.op=setArg({...call.op,type:'eidovel_module_repeat'},'TIMES',{type:'math_number',id:'t',fields:{NUM:3}});
  const repeated={...plan,nodes:[src,call],outputs:[call.id],train:undefined,losses:undefined};
  expect(checkNetwork(repeated).params).toBe(1632);
  call.op.fields!.WEIGHTS='shared';
  expect(checkNetwork(repeated).params).toBe(544);
});
it.each(probeExamples)('isolates $name for one forward and backward pass',async({workspace})=>{
  const before=tf.memory().numTensors;
  const state=workspace();
  const [plan]=readNetworks(state);
  const draft=sampleDefinition(state,plan);
  const shapes=moduleHints(draft.def)!.shapes;
  const sample=await testModule(draft.state,String(draft.def.fields?.NAME),shapes);
  expect(sample.params).toBe(checkNetwork(plan).params);
  expect(sample.activations.length).toBeGreaterThan(0);
  expect(sample.values.every(v=>v.every(Number.isFinite))).toBe(true);
  expect(tf.memory().numTensors).toBe(before);
});
it('keeps stable identities, positions and linked widths across editing and nesting',()=>{
  const state=EXAMPLES.find(e=>e.id==='autoencoder')!.workspace();
  const [plan]=readNetworks(state);
  const n=plan.nodes[1];
  n.relative='UNITS';
  n.op=setArg(n.op,'UNITS',makeOp('auto_size','relative',{MODE:'half'}));
  n.position={x:123,y:155};
  const next=writeNetwork(state,plan);
  const [edited]=readNetworks(next);
  expect(edited.nodes[1]).toMatchObject({relative:'UNITS',id:n.id,position:n.position});
  expect(checkNetwork(edited).params).toEqual(22);
  const folded=extractModule(next,edited,[n.id,edited.nodes[2].id],'Half');
  const [model]=readNetworks(folded);
  expect(checkNetwork(model).params).toEqual(22);
  expect(modulePlan(folded,'Half').nodes[1].position).toEqual(n.position);
  const nested=extractModule(folded,model,model.nodes.slice(1,3).map(v=>v.id),'Outer');
  expect(checkNetwork(readNetworks(nested)[0]).params).toEqual(22);
});
