import {useMemo,useState} from 'react';
import { child, diagramId, makeOp, blockScalar, parseFormula, runFormula, type AstBlock } from '@gradflow/core';
import * as tf from '@tensorflow/tfjs';
import { ToolDialog } from './ArchitectureTools';

const unary=['neg','abs','square','sqrt','exp','log','tanh','sigmoid','relu','softplus','sin','cos'];
const binary=['add','sub','mul','div','min','max'];
const variable=(ARG='x')=>makeOp('formula_arg',diagramId(),{ARG});
const operation=(OP:string,A=variable(),B=variable())=>binary.includes(OP)?
  makeOp('formula_binary',diagramId(),{OP},{A,B}):makeOp('formula_unary',diagramId(),{OP},{A});

function postfix(b:AstBlock,terms:unknown[]=[]){
  if(terms.length>=96)throw new Error('Use up to 96 terms.');
  if(b.type==='math_number')terms.push(Number(b.fields?.NUM));
  else if(b.type==='gradflow_formula_arg')terms.push(b.fields?.ARG);
  else{
    const a=child(b,'A'),right=child(b,'B');
    if(!a)throw new Error('Open the source in Blocks to edit dynamic expressions.');
    postfix(a,terms);
    if(right)postfix(right,terms);
    terms.push(b.fields?.OP);
  }
  return terms;
}
function sample(formula:AstBlock,weight:number,range:number){
  try{
    const code=parseFormula(postfix(formula),'activation');
    const {y,dy}=tf.tidy(()=>{
      const x=tf.tensor1d(Array.from({length:121},(_,i)=>(i-60)*range/60)),w=tf.scalar(weight);
      const f=(t:tf.Tensor)=>runFormula(code,{x:t,weight:w});
      return {y:Array.from(f(x).dataSync()),dy:Array.from(tf.grad(t=>tf.sum(f(t)))(x).dataSync())}
    });
    if(!y.every(Number.isFinite)||!dy.every(Number.isFinite))return {error:'Non-finite value or derivative. Check division, square roots, logs and large exponents.'};
    const peak=Math.max(1,...y.map(Math.abs),...dy.map(Math.abs));
    const points=(values:number[])=>values.map((v,i)=>[12+3.3*i,85-72*v/peak].join(',')).join(' ');
    const hist=Array<number>(16).fill(0);
    for(const v of y)hist[Math.min(15,Math.floor((v/peak+1)*8))]++;
    return {curve:points(y),derivative:points(dy),y,dy,peak,hist};
  }catch(e){return {error:(e as Error).message}}
}
export function FormulaStudio({initial,done,close}:{initial?:AstBlock;done:(formula:AstBlock)=>void;close:()=>void}){
  const [history,push]=useState<AstBlock[]>(()=>[initial??operation('mul',variable(),operation('sigmoid'))]);
  const tree=history.at(-1)!;
  const [at,select]=useState(tree.id);
  const [weight,coefficient]=useState(1),[range,scale]=useState(4),[index,probe]=useState(60);
  const preview=useMemo(()=>sample(tree,weight,range),[tree,weight,range]);
  const terms:{b:AstBlock;depth:number}[]=[];
  function walk(b:AstBlock,depth=0){
    terms.push({b,depth});
    for(const k of ['A','B']){const c=child(b,k);if(c)walk(c,depth+1)}
  }
  walk(tree);
  const focus=terms.find(t=>t.b.id===at)?.b??tree;
  function replace(next:AstBlock){
    const map=(b:AstBlock):AstBlock=>{
      if(b.id===focus.id)return next;
      const inputs={...b.inputs};
      for(const k of ['A','B']){const c=child(b,k);if(c)inputs[k]={block:map(c)};}
      return {...b,inputs};
    };
    push([...history.slice(-39),map(tree)]);select(next.id);
  }
  const action=String(focus.fields?.ARG??focus.fields?.OP??'constant');
  return <ToolDialog title="Activation editor" close={close}>
    <p>Select any term to change it, or wrap it in a new operation. Each row becomes an editable formula block.</p>
    <div className="formula-tree">
      {terms.map(({b,depth})=><button key={b.id} aria-pressed={focus.id===b.id} onClick={()=>select(b.id)}
        style={{marginLeft:Math.min(depth,14)*14}}>{depth?'↳ ':''}{String(b.fields?.ARG??b.fields?.OP??b.fields?.NUM??'Block')}</button>)}
    </div>
    <div className="arch-controls">
      <label>Term<select value={action} onChange={e=>{
        const op=e.target.value;
        replace(op==='constant'?blockScalar(1,diagramId()):['x','weight'].includes(op)?variable(op):operation(op,child(focus,'A')??variable(),child(focus,'B')??variable()));
      }}>{['x','weight','constant',...unary,...binary].map(k=><option key={k}>{k}</option>)}</select></label>
      {action==='constant'&&<label>Value<input type="number" step="any" value={Number(focus.fields?.NUM??0)} onChange={e=>replace(blockScalar(Number(e.target.value),diagramId()))}/></label>}
      <label>Wrap in<select aria-label="Wrap in" value="" disabled={terms.length>94} onChange={e=>replace(operation(e.target.value,focus))}>
        <option value="" disabled>Operation…</option>{[...unary,...binary].map(k=><option key={k}>{k}</option>)}</select></label>
      <label>Range ±<input type="number" min=".1" max="100" step=".1" value={range} onChange={e=>scale(Math.min(100,Math.max(.1,Number(e.target.value))))}/></label>
      {terms.some(t=>t.b.fields?.ARG==='weight')&&<label>Preview weight<input type="number" value={weight} step=".1" onChange={e=>coefficient(Number(e.target.value))}/></label>}
    </div>
    {'curve' in preview&&preview.y?<div className="formula-plot">
      <svg viewBox="0 0 420 184" aria-label="Output and derivative">
        <path d="M12 85H408 M210 8V162" stroke="var(--rule)" fill="none"/>
        <polyline points={preview.curve} fill="none" stroke="var(--accent)" strokeWidth="2"/>
        <polyline points={preview.derivative} fill="none" stroke="#a23165" strokeWidth="1.7" strokeDasharray="4 3"/>
        <path d={'M'+(12+3.3*index)+' 8V162'} stroke="var(--ink-faint)"/>
        {preview.hist.map((v,i)=><rect key={i} x={12+i*24.75} width={22} height={v*15/Math.max(...preview.hist)}
          y={183-v*15/Math.max(...preview.hist)} fill="#8191ad"/>)}
      </svg>
      <input type="range" min={0} max={120} value={index} aria-label="Sample x" onChange={e=>probe(Number(e.target.value))}/>
      <div>x {((index-60)*range/60).toFixed(2)} · <b style={{color:'var(--accent)'}}>f {preview.y[index].toPrecision(4)}</b> · <b style={{color:'#a23165'}}>f′ {preview.dy[index].toPrecision(4)}</b></div>
      <small>Vertical range ±{preview.peak.toPrecision(3)} · bars show output distribution</small>
    </div>:<p role="alert">{preview.error}</p>}
    <footer><button disabled={history.length===1} onClick={()=>{push(history.slice(0,-1));select(history.at(-2)!.id)}}>Undo</button>
    <button className="net-apply" disabled={!!preview.error} onClick={()=>done(tree)}>Use activation</button></footer>
  </ToolDialog>;
}
