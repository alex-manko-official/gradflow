import {beforeAll,describe,it,expect} from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import {architectureModules,architectureModule,type ArchitectureModule} from '../src/architectureModules';
import {importModule} from '../src/moduleFile';
import {modulePlan,moduleHints} from '../src/modulePlan';
import {testModule} from '../src/moduleTest';
import {checkNetwork} from '../src/networkCheck';
import {adjustAxes,axisNames,insertAxis,linkedSizes,updateSize,sizeExpression,sizeTerm,estimateNetwork,replaceLayer} from '../src/architecture';
import {readNetworks,setArg} from '../src/blueprint';
import {starterNetwork,writeNetwork} from '../src/networkEdit';
beforeAll(async()=>{await tf.setBackend('cpu');await tf.ready()});
describe('architecture library',()=>{
  it.each(Object.keys(architectureModules) as ArchitectureModule[])('opens, checks and evaluates %s',async name=>{
    const {state}=importModule({},architectureModule(name));
    const shape=moduleHints(state.blocks!.blocks![0])!.shapes;
    const plan=modulePlan(state,name);
    const report=checkNetwork(plan);
    expect(report.problems).toEqual([]);
    const run=await testModule(state,name,shape);
    expect(run.outputs[0]).toEqual(report.details.get(plan.outputs[0])?.shape);
    expect(run.params).toBe(report.params);
  });
  it('updates dependent widths and preserves names after applying to blocks',()=>{
    const plan=starterNetwork({});
    const layer=plan.nodes[1];
    layer.op=setArg(layer.op,'UNITS',sizeExpression(sizeTerm('width',4),'multiply',sizeTerm('ratio',2)));
    const p=updateSize(plan,'width',6);
    expect(linkedSizes(p).get('width')).toBe(6);
    const axis={type:'op_axis',action:'reverse',count:2,axis:0,index:0} as const;
    const next=insertAxis(p,p.nodes[1],axis,['Hidden'],['Vector']);
    const [copy]=readNetworks(writeNetwork({},next.plan));
    const report=checkNetwork(copy);
    expect(report.problems).toEqual([]);
    expect(report.details.get(next.id)?.shape).toEqual([12]);
    expect(axisNames(copy.nodes.find(n=>n.id===next.id)!,[12])).toEqual(['Vector']);
    expect(estimateNetwork(copy,report,16).training).toBeGreaterThan(0);
    expect(adjustAxes([12],['Hidden'],{...axis,action:'split',count:4}).shape).toEqual([3,4]);
    expect(checkNetwork(replaceLayer(copy,copy.nodes.find(n=>n.id===next.id)!,'gelu')).problems).toEqual([]);
  });
});

import {EXAMPLES} from '../src/examples';
import {expandedNetwork,groupLayers,collapseGroups} from '../src/expansion';
it.each([false,true])('expands Mini ViT as an editable training graph, math=%s',async math=>{
  const state=EXAMPLES.find(e=>e.id==='mini-vit')!.workspace();
  const [original]=readNetworks(state);
  const expanded=expandedNetwork(state,original,math);
  const report=checkNetwork(expanded);
  expect(report.problems).toEqual([]);
  expect(report.params).toBe(checkNetwork(original).params);
  expect(expanded.nodes.length).toBeGreaterThan(original.nodes.length);
  const next=writeNetwork(state,expanded);
  const [copy]=readNetworks(next);
  expect(copy.locked).toBeUndefined();
  expect(checkNetwork(copy).params).toBe(report.params);
  expect(checkNetwork(copy).problems).toEqual([]);
});
it('stores groups without changing layers or counts',()=>{
  const state=EXAMPLES.find(e=>e.id==='mini-vit')!.workspace();
  const [original]=readNetworks(state);
  const folded=groupLayers(original,original.nodes.slice(1,4).map(n=>n.id),'Front end');
  const [copy]=readNetworks(writeNetwork(state,folded));
  expect(copy.nodes[1].group?.name).toBe('Front end');
  expect(collapseGroups(copy,checkNetwork(copy)).plan.nodes.length).toBe(copy.nodes.length-2);
  expect(checkNetwork(copy).params).toBe(checkNetwork(original).params);
});
