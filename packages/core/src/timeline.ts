import * as tf from '@tensorflow/tfjs-core';
import type { LayersModel } from '@tensorflow/tfjs-layers';
import { type Model, type Tensor, type LossName, GradflowError } from './ir';
import { buildCompiled, disposeModel, installModelWeights, weightSlots, evaluationTarget, type ModelWeight } from './engine';
import { asArray, inputSize } from './graph';
import { connections } from './nativeNetwork';
import { alignPaddedInputs } from './sequenceBatch';
import { checkedSize } from './tensor';
import { restoreModel, serializeModel } from './modelFile';
import { inspectModel } from './network';
import type { InspectionEvent } from './interpreter';

export interface WeightFrame {
  epoch: number;
  weights: ModelWeight[];
  loss?: number;
  accuracy?: number;
}

export interface WeightTrace {
  id:string;
  name:string;
  model:Model;
  kind:'epoch'|'step';
  inputs:Tensor[];
  targets?:Tensor[];
  frames:WeightFrame[];
  current?:WeightFrame;
  stride:number;
  frameBytes:number;
  step:number;
  checkpoint?:string;
  source?:string;
}

function shapeOnly(model:Model):Model {
  const {native,training,history,trainedEpoch,...meta}=model;
  return {...meta,layers:meta.layers.slice(),frozen:model.frozen && structuredClone(model.frozen),
    ...(training?.labelSmoothing && { training:{labelSmoothing:training.labelSmoothing} })};
}

/** Match the same operation across unrolled cell applications. Layer order alone
 * is insufficient because graph traversal may visit the last time step first. */
export function sequenceLayer(model: Model, current: number, step: number): number {
  const steps = model.layerSteps;
  if (!steps || !step || steps[current] === step) return current;
  const candidates = steps.flatMap((s, i) => s === step ? [i] : []);
  const group = model.weightGroups?.[current];
  const source = model.layerIds?.[current];
  const match = candidates.find(i => group && model.weightGroups?.[i] === group) ??
    candidates.find(i => source && model.layerIds?.[i] === source && model.layers[i].type === model.layers[current].type);
  if (match !== undefined) return match;
  return candidates.find(i => model.weightGroups?.[i]) ?? candidates[0] ?? current;
}

function take(weights: ReturnType<typeof weightSlots>):ModelWeight[] {
  return weights.map(({layer,name,variable})=>{
    const value=variable.read();
    return {layer,name,shape:value.shape.slice(),values:new Float32Array(value.dataSync())};
  });
}
function sample(t:Tensor,count:number):Tensor {
  const size=t.data.length/t.shape[0];
  return {...t,shape:[count,...t.shape.slice(1)],data:t.data.slice(0,size*count),
    ...(t.lossMask && {lossMask:t.lossMask.slice(0,size*count)})};
}
function captureRows(trace:WeightTrace, event:Exclude<InspectionEvent,{kind:'step'}>) {
  const x=asArray(event.inputs), y=asArray(event.targets);
  const bytes=[...x,...y].reduce((n,t)=>n+(t.data.byteLength+(t.lossMask?.byteLength??0))/t.shape[0],0);
  const rows=Math.min(x[0].shape[0],64,Math.floor(2*1024*1024/bytes));
  if (!rows) return;
  trace.inputs=alignPaddedInputs(trace.model,x.map(t=>sample(t,rows)));
  trace.targets=y.map((t,i)=>evaluationTarget(trace.model,trace.inputs[0],sample(t,rows),i));
}

let serial=0;
function makeTrace(model: Model,name:string): WeightTrace {
  return {id:'trace_'+(++serial), name,model:shapeOnly(model),kind:'epoch',inputs:[],frames:[],stride:1,step:0,frameBytes:0};
}

/** Bounded plain arrays only. No layer variables or borrowed tensors survive a runner. */
export class WeightTimeline {
  traces:WeightTrace[]=[];
  error='';
  private live = new WeakMap<Model,WeightTrace>();
  constructor(readonly budget=48*1024*1024, readonly maxFrames=1001) {}
  private include(t:WeightTrace){
    this.traces.unshift(t);
    if(this.traces.length>8)this.traces.pop();
  }
  addArchive(t:WeightTrace) {
    if(t.frameBytes*t.frames.length>this.budget)throw new Error('History exceeds the snapshot budget.');
    t.id='trace_'+(++serial);
    this.include(t);
    this.trim(t);
  }
  private trim(t:WeightTrace) {
    const size=()=>this.traces.reduce((sum,s)=>sum+s.frameBytes*s.frames.length,0);
    while(size()>this.budget && this.traces.length>1){
      const other=this.traces.slice().reverse().find(s=>s!==t)!;
      if(other.frames.length>1 && other.current) other.frames=[other.current];
      else this.traces.splice(this.traces.indexOf(other),1);
    }
  }
  private locate(model:Model) {
    let t=this.live.get(model);
    if(!t || !this.traces.includes(t)){
      t=makeTrace(model,'Model '+(this.traces.length+1));
      this.live.set(model,t);this.include(t);
    }
    return t;
  }
  private record(t:WeightTrace,model:Model,epoch:number,end:number,force=false) {
    if(!model.native)return false;
    const slots=weightSlots(model.native as LayersModel);
    const bytes=slots.reduce((n,w)=>n+w.variable.read().size*4,0);
    t.frameBytes=bytes;
    if(bytes>this.budget)throw new Error('This model exceeds the snapshot budget.');
    const limit=Math.max(1,Math.min(this.maxFrames,Math.floor(this.budget/Math.max(1,bytes))));
    if(!t.frames.length)t.stride=Math.max(1,Math.ceil((end-epoch)/Math.max(1,limit-1)));
    if (!force && epoch!==0 && epoch!==end && epoch%t.stride) return false;
    const f:WeightFrame={epoch,weights:take(slots), loss:model.history?.losses[epoch-1],accuracy:model.history?.accs[epoch-1]};
    t.frames=t.frames.filter(x=>x.epoch!==epoch);
    if(limit===1)t.frames=[];
    else if(t.frames.length>=limit){
      t.stride*=2;
      t.frames=t.frames.filter((_,i)=>i%2===0);
    }
    t.current=f;
    t.frames.push(f);
    if(t.frames.at(-2) && t.frames.at(-2)!.epoch>epoch) t.frames.sort((a,b)=>a.epoch-b.epoch);
    this.trim(t);
    return true;
  }
  observe(model: Model,event:InspectionEvent) {
    try {
      let t=this.locate(model);
      if (event.kind==='epoch' && (event.epoch===0 && t.frames.length || t.kind==='step')){
        t=makeTrace(model,t.name+' · fit'); this.include(t);this.live.set(model,t);
      }
      if(event.kind!=='step' && (!t.inputs.length || event.kind==='backward' || event.epoch===0))
        captureRows(t,event);
      if(event.kind==='epoch')return this.record(t,model,event.epoch,event.end,!t.frames.length);
      t.kind='step';
      if(event.kind==='backward' && t.current)return false;
      if(event.kind==='step')t.step++;
      return this.record(t,model,t.step,0);
    } catch(e) {this.error=(e as Error).message;return false;}
  }
  finish(model: Model,name?:string) {
    const t=this.locate(model);
    if(name)t.name=name;
    t.model=shapeOnly(model);
    if(model.native && model.status==='trained')this.record(t,model,t.kind==='step'?t.step:model.trainedEpoch??0,0,true);
    return t;
  }
  attach(model:Model,text:string){
    const t=this.live.get(model);
    if(t)t.checkpoint=text;
  }
  async open(text:string,name:string){
    const prior=this.traces.find(t=>t.checkpoint===text && t.source===name);
    if(prior)return prior;
    const model=await restoreModel(text);
    try {
      const t=this.finish(model,name);
      t.checkpoint=text;t.source=name;
      return t;
    }finally{disposeModel(model);}
  }
  /** Compile a separate instance so a program that only builds layers can be explored at epoch zero. */
  initialize(trace:WeightTrace,shape:number[]) {
    const m=shapeOnly(trace.model);
    m.inputShape=inputSize(m.graph?.inputs[0]??shape);
    m.inputDim=checkedSize(m.inputShape);
    const report=inspectModel(m);
    const heads=connections(m).outputs;
    const inferred:LossName[]=heads.map(i=>{
      const op=m.layers[i];
      if(op.type==='activation' && op.name==='sigmoid')return 'bce';
      return (report.layers[i]?.output?.at(-1)??0)>1 ? 'crossentropy':'mse';
    });
    m.compile??={optimizer:'adam',lr:0.001,loss:inferred[0],headLosses:heads.length>1?inferred:undefined};
    const names=heads.map((n,i)=>{
      const loss=m.compile!.headLosses?.[i]??m.compile!.loss;
      const count=loss==='crossentropy'?report.layers[n]?.output?.at(-1)??2:loss==='bce'?2:0;
      if(count>4096)throw new Error('Use up to 4096 classes.');
      return Array.from({length:count},(_,j)=>'class '+j);
    });
    m.classNames=names[0].length?names[0]:undefined;
    m.headClasses=heads.length>1?names:undefined;
    try {
      m.native=buildCompiled(m,names[0].length||1);m.status='trained';
      this.record(trace,m,0,0,true);
      trace.model=shapeOnly(m);
    }finally{disposeModel(m);}
  }
}

export function previewFrame(model:Model,weights:ModelWeight[]) {
  const copy=shapeOnly(model);
  installModelWeights(copy,weights);
  return copy;
}

/** Save a new file from a private copy. Only a matching checkpoint has valid optimizer moments. */
export async function saveFrame(trace:WeightTrace,frame:WeightFrame,weights:ModelWeight[],frozen:Model['frozen']) {
  const resume=trace.current===frame && trace.checkpoint;
  const model=resume?await restoreModel(resume):previewFrame(trace.model,weights);
  try{
    if(resume){
      const slots=weightSlots(model.native as LayersModel);
      if(slots.length!==weights.length)throw new GradflowError('This checkpoint has a different topology.');
      slots.forEach(({variable,name,layer},i)=>{
        const w=weights[i];
        if(name!==w.name || layer!==w.layer || variable.shape.join()!==w.shape.join())
          throw new GradflowError('Weight layout changed. Reopen this model.');
        tf.tidy(()=>{variable.write(tf.tensor(w.values,w.shape,'float32'));});
      });
    }
    model.frozen=frozen && structuredClone(frozen);
    return await serializeModel(model);
  } finally {disposeModel(model);}
}
