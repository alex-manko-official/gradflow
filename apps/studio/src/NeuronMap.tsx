import { useEffect, useMemo, useRef, useState, type MouseEvent } from 'react';
import { type Model, type ModelProbe, type ModelWeight, layerName, connections, weightLinks } from '@gradflow/core';
import { edgeRenderer, type Stroke } from './edgeRenderer';

type Props={model:Model;weights:ModelWeight[];probe:ModelProbe;gradient:boolean;layer:number;slot:number;cell:number;
  choose:(layer:number,slot?:number,index?:number)=>void;onLens:()=>void};
type Dot={key:string;x:number;y:number;layer:number;start:number;end:number;value:number;bias?:number;biasIndex?:number;group:boolean};
type Line={from:Dot;to:Dot;value?:number;weight?:number;grad?:number;index?:number;source?:number;count:number};
type Filter='all'|'positive'|'negative';
type Highlight='network'|'adjacent'|'paths';
type Column={layer:number;name:string;dots:Dot[];x:number;y:number;size:number;level:number;full:boolean;dense:boolean};
const rgb=(n:number):[number,number,number]=>n>0?[37,124,82]:n<0?[193,72,54]:[158,146,127];
const color=(n:number)=>'rgb('+rgb(n).join(',')+')';
const pretty=(n?:number)=>n===undefined?'—':Number(n.toPrecision(4)).toString();
const unit=(d:Dot)=>d.end-d.start===1?String(d.start+1):(d.start+1)+'–'+d.end;
const isDense=(m:Model,i:number)=>['linear','dense'].includes(m.layers[i]?.type);
const pointwise=['activation','batchnorm','dropout','layernorm','formula_activation','reshape','flatten'];
function layout(model:Model,ws:ModelWeight[],probe:ModelProbe,gradient:boolean,zoom:number,focus:number,windowAt:number|null,extent:number[]) {
  const graph=connections(model),links=weightLinks(model);
  const columns=new Map<number,Column>(), edges:Line[]=[];
  const levels:Column[][]=[];
  const capacity=zoom<0.44?1:zoom<0.75?6:zoom<1.6?24:48;
  const data=(i:number)=>i<0?probe.inputs[-i-1]:probe.layers[i].activation;
  const title=(i:number)=>i<0?'Input '+(-i):'L'+(i+1)+' · '+layerName(model.layers[i]);
  const order=[...graph.inputs.map((_,i)=>-i-1),...model.layers.map((_,i)=>i)];
  const cap=Math.min(capacity,Math.max(4,Math.floor(Math.sqrt(60000/order.length))));
  for(const i of order){
    const t=data(i);
    const parents=graph.parents[i]??[];
    const level=parents.length?Math.max(...parents.map(p=>columns.get(p)!.level))+1:0;
    const dense=isDense(model,i);
    const size=t.data.length;
    const aggregate=t.shape.length>2||i>=0 && !dense && !pointwise.includes(model.layers[i].type)&&model.layers[i].type!=='merge';
    const groupSize=aggregate?size:Math.ceil(size/cap);
    const dots:Dot[]=[];
    const expanded=windowAt!==null&&i===focus&&!aggregate;
    const begin=expanded?Math.min(windowAt!,Math.max(0,size-cap)):0;
    const limit=expanded?Math.min(begin+cap,size):size;
    const stride=expanded?1:Math.max(1,groupSize);
    const bias=dense?ws.filter(w=>w.layer===(links?.[i]??i))[1]:undefined;
    for(let start=begin;start<limit;start+=stride){
      const end=Math.min(start+stride,limit);
      let value=0;
      for(let j=start;j<end;j++)value+=t.data[j]/(end-start);
      dots.push({key:i+':'+start,layer:i,start,end,value,x:0,y:0,group:end-start>1,
        bias:end-start===1?bias?.values[start]:undefined,biasIndex:bias?1:undefined});
    }
    const col={layer:i,name:title(i),dots,size,level,x:0,y:0,full:!aggregate,dense};
    columns.set(i,col);(levels[level]??=[]).push(col);
  }
  const narrow=extent[0]<500;
  const inset=narrow?44:75;
  const step=Math.round(zoom*Math.max(narrow?82:125,Math.min(196,(extent[0]-inset*2-3)/Math.max(levels.length-1,1))));
  const rowPadding=narrow?52:68;
  const pitch=Math.min(34,...levels.map(row=>(extent[1]-row.length*rowPadding-12)/row.reduce((n,c)=>n+c.dots.length,0)));
  const gap=Math.max(13,Math.floor(Math.max(pitch,narrow?13:19)*zoom));
  const radius=Math.min(zoom<1.2?10:13,Math.max(4,Math.floor((gap-4)/2)));
  const colHeight=(c:Column)=>c.dots.length*gap+rowPadding;
  const height=Math.max(185,...levels.map(row=>row.reduce((n,c)=>n+colHeight(c),0)))+8;
  const width=step*(levels.length-1)+2*inset;
  for(const row of levels){
    let top=(height-row.reduce((n,c)=>n+colHeight(c),0))/2;
    for(const c of row){
      c.x=inset+c.level*step;c.y=top+12;
      c.dots.forEach((d,i)=>{d.x=c.x;d.y=c.y+(narrow?23:32)+i*gap;});
      top+=colHeight(c);
    }
  }
  let peak=0;
  for(const [i,c] of columns){
    if(i<0)continue;
    const spec=model.layers[i];
    const kernel=c.dense?ws.find(w=>w.layer===(links?.[i]??i)):undefined;
    const derivative=probe.layers[i].weights[0]?.gradient?.data;
    let offset=0;
    for(const parent of graph.parents[i]){
      const prev=columns.get(parent)!;
      const weighted=kernel && kernel.shape.length===2 && kernel.shape[0]===prev.size && kernel.shape[1]===c.size;
      for(const to of c.dots)for(const from of prev.dots){
        if(!weighted){
          const direct=(pointwise.includes(spec.type)||spec.type==='merge') && c.full && prev.full;
          if(direct&&(from.end+offset<=to.start||from.start+offset>=to.end))continue;
          edges.push({from,to,count:0});continue;
        }
        let best=-1,mag=-1;
        for(let a=from.start;a<from.end;a++)for(let b=to.start;b<to.end;b++){
          const index=a*c.size+b;
          const val=gradient?derivative?.[index]:kernel.values[index];
          if(val!==undefined&&Math.abs(val)>mag){mag=Math.abs(val);best=index;}
        }
        if(best<0)continue;
        peak=Math.max(peak,mag);
        edges.push({from,to,value:gradient?derivative![best]:kernel.values[best],index:best,weight:kernel.values[best],
          grad:derivative?.[best],source:data(parent).data[Math.floor(best/c.size)],count:(from.end-from.start)*(to.end-to.start)});
      }
      if(spec.type==='merge'&&spec.op==='concat')offset+=prev.size;
    }
  }
  return {columns,edges,peak,width,height,radius,cap,compact:step<120};
}
function distance(line:Line,x:number,y:number) {
  const dx=line.to.x-line.from.x,dy=line.to.y-line.from.y;
  const t=Math.max(0,Math.min(1,((x-line.from.x)*dx+(y-line.from.y)*dy)/(dx*dx+dy*dy)));
  return Math.hypot(line.from.x+dx*t-x,line.from.y+dy*t-y);
}
export default function NeuronMap({model,weights,probe,gradient,layer,slot,cell,choose,onLens}:Props) {
  const canvas=useRef<HTMLCanvasElement>(null);
  const view=useRef<HTMLDivElement>(null);
  const [extent,resize]=useState([720,430]);
  useEffect(()=>{
    const node=view.current!;
    const observer=new ResizeObserver(()=>resize([node.clientWidth,node.clientHeight]));
    observer.observe(node);
    return ()=>observer.disconnect();
  },[]);
  const renderer=useRef<ReturnType<typeof edgeRenderer>>();
  const [zoom,scale]=useState(1);
  const [filter,sign]=useState<Filter>('all');
  const [min,threshold]=useState(0);
  const [top,keep]=useState(0);
  const [highlight,focus]=useState<Highlight>('network');
  const [page,windowAt]=useState<number|null>(null);
  const [point,setPoint]=useState<Dot>();
  const [over,hover]=useState<Line>();
  const [tip,hint]=useState('');
  const [flow,animate]=useState(false);
  const [step,advance]=useState(-1);
  const map=useMemo(()=>layout(model,weights,probe,gradient,zoom,layer,page,extent),[model,weights,probe,gradient,zoom,layer,page,extent]);
  const current=map.columns.get(layer)!;
  const selected=point && (point.layer<0||point.layer===layer&&!current.dense)?map.columns.get(point.layer)?.dots.find(d=>d.start===point.start):
    current.dots.find(d=>cell%current.size>=d.start&&cell%current.size<d.end);
  const depth=map.columns.get(model.layers.length-1)!.level;
  useEffect(()=>{windowAt(null);setPoint(d=>d?.layer===layer?d:undefined);},[layer]);
  useEffect(()=>{hover(undefined);hint('');},[map]);
  useEffect(()=>{
    if(!flow)return;
    const timer=window.setInterval(()=>advance(i=>i>=depth+1?0:i+1),640);
    return ()=>window.clearInterval(timer);
  },[flow,depth]);
  const lines=useMemo(()=>{
    let result=map.edges.filter(e=>e.value===undefined||(Math.abs(e.value)>=map.peak*min/100&&
      (filter==='all'||(filter==='positive'?e.value>0:e.value<0))));
    if(top){
      const counts=new Map<string,number>();
      result=result.slice().sort((a,b)=>Math.abs(b.value??0)-Math.abs(a.value??0)).filter(e=>{
        if(e.value===undefined)return true;
        const n=counts.get(e.to.key)??0;counts.set(e.to.key,n+1);return n<top;
      });
    }
    if(selected&&highlight==='adjacent')return result.filter(e=>e.from===selected||e.to===selected);
    if(selected&&highlight==='paths'){
      const back=new Set([selected]),next=new Set([selected]);
      const sorted=result.slice().sort((a,b)=>a.to.x-b.to.x);
      for(const e of sorted)if(next.has(e.from))next.add(e.to);
      for(const e of sorted.reverse())if(back.has(e.to))back.add(e.from);
      return result.filter(e=>back.has(e.to)||next.has(e.from));
    }
    return result;
  },[map,min,filter,top,selected,highlight]);
  const activeLevel=gradient?depth-step:step;
  useEffect(()=>{
    renderer.current=edgeRenderer(canvas.current!);
    return ()=>renderer.current?.dispose();
  },[]);
  useEffect(()=>{
    const strokes:Stroke[]=[];
    for(const edge of lines) {
      const {from,to,value}=edge;
      const chosen=edge===over||slot===0&&edge.index===cell&&to.layer===layer;
      const level=map.columns.get(to.layer)!.level;
      const intensity=value===undefined?0.12:Math.sqrt(Math.abs(value)/(map.peak||1));
      const alpha=flow&&level!==activeLevel?0.08:chosen?1:value===undefined?0.54:0.14+0.74*intensity;
      const rgbColor=rgb(value??0);
      strokes.push({x:from.x,y:from.y,toX:to.x,toY:to.y,width:chosen?4.8:0.7+2.6*intensity,
        color:[...rgbColor,alpha]});
    }
    renderer.current!.draw(strokes,map.width,map.height);
  },[lines,map,over,cell,slot,layer,activeLevel,flow]);
  const at=(e:MouseEvent<SVGSVGElement>)=>{
    const rect=e.currentTarget.getBoundingClientRect();
    let result:Line|undefined,near=6;
    for(const edge of lines){
      if(edge.index===undefined)continue;
      const d=distance(edge,e.clientX-rect.left,e.clientY-rect.top);
      if(d<near){result=edge;near=d;}
    }
    return result;
  };
  const zoomBy=(d:number)=>scale(z=>Math.max(0.35,Math.min(2.5,+(z+d).toFixed(2))));
  const description=over?'L'+(over.to.layer+1)+' · '+unit(over.from)+' → '+unit(over.to)+'   w '+pretty(over.weight)+'   ∂ '+pretty(over.grad)+
    '   input × w '+pretty(over.source!*over.weight!)+(over.count>1?'   peak of '+over.count:''):tip;
  return <section className="neuron-map">
    <div className="nm-tools">
      <select aria-label="Connection sign" value={filter} onChange={e=>sign(e.target.value as Filter)}>
        <option value="all">Both signs</option><option value="positive">Positive</option><option value="negative">Negative</option>
      </select>
      <label title="Hide connections below a percentage of the largest magnitude">Min {min}%
        <input aria-label="Minimum magnitude" type="range" min={0} max={100} value={min} onChange={e=>threshold(+e.target.value)}/></label>
      <select aria-label="Strongest connections" value={top} onChange={e=>keep(+e.target.value)}>
        <option value={0}>All links</option>{[1,3,5,10].map(n=><option key={n} value={n}>Top {n} per node</option>)}
      </select>
      <select aria-label="Trace connections" value={highlight} onChange={e=>focus(e.target.value as Highlight)}>
        <option value="network">Whole graph</option><option value="adjacent">Selected links</option><option value="paths">Trace paths</option>
      </select>
      <button aria-pressed={flow} onClick={()=>{advance(0);animate(!flow);}}>{flow?'Stop flow':gradient?'Reverse flow':'Show flow'}</button>
    </div>
    <div className="nm-legend"><span>+ positive</span> <span>− negative</span> · {gradient?'gradient':'weight'} · size by magnitude · ring = bias · fill = activation</div>
    <div className="nm-viewport" ref={view}>
      <div className="nm-surface" style={{width:map.width,height:map.height}}>
        <canvas aria-hidden ref={canvas}/>
        <svg width={map.width} height={map.height} aria-label="Neuron connections" onMouseMove={e=>{if(e.target===e.currentTarget){hover(at(e));hint('');}}}
          onMouseLeave={()=>{hover(undefined);hint('');}} onClick={e=>{
            const hit=at(e);if(hit?.index!=null){choose(hit.to.layer,0,hit.index);setPoint(undefined);}
          }}>
          {[...map.columns.values()].map(col=>{
            const {layer:i,dots,x,y}=col;
            const on=()=>{if(i>=0){choose(i);setPoint(undefined);}};
            return <g key={i}>
              <text className="nm-title" x={x} y={y} textAnchor="middle" fill={i===layer?'var(--accent)':'var(--ink)'}
                onClick={e=>{e.stopPropagation();on();}}>{map.compact&&i>=0?'Layer '+(i+1):col.name.length>21?col.name.slice(0,19)+'…':col.name}</text>
              {dots.map((d,k)=>{
                const r=map.radius;
                const num=d.value;
                const intensity=Math.tanh(Math.abs(num));
                const click=()=>{
                  setPoint(d);
                  if(i>=0)choose(i,d.biasIndex??0,d.biasIndex===undefined&&!col.dense?0:d.start);
                  else if(highlight==='network')focus('paths');
                };
                const label=col.name+' · '+unit(d)+' · '+(d.group?'mean ':'')+pretty(num)+(d.bias!==undefined?' · bias '+pretty(d.bias):'');
                return <g key={k} className="nm-dot" transform={'translate('+x+','+d.y+')'}
                  opacity={flow&&(gradient?col.level<activeLevel:col.level>activeLevel)?0.38:1}
                  onClick={e=>{e.stopPropagation();click();}} aria-label={label} role="button" tabIndex={0}
                  onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();click();}}}
                  onMouseEnter={()=>{hover(undefined);hint(label);}} onMouseLeave={()=>hint('')}>
                  {selected===d&&<circle r={r+5} stroke="#b48523" fill="none" strokeWidth="1.8"/>}
                  <circle r={r} fill="var(--paper-hi)" stroke={d.bias==null?'#928675':color(d.bias)} strokeWidth={d.bias===undefined?1:1+3*Math.tanh(Math.abs(d.bias)*2)}/>
                  <circle r={r-2} fill={color(num)} opacity={0.1+intensity*0.88}/>
                  <text className="nm-number" textAnchor="middle" dy="3" fill={intensity>0.64?'white':'var(--ink)'}>{d.group?'…':r>=10&&d.start<99?d.start+1:''}</text>
                  {(d.group||zoom>=1.25)&&<text x={r+5} dy="3" className="nm-val">{d.group?unit(d):pretty(num)}</text>}
                </g>;
              })}
              <text x={x} y={dots.at(-1)!.y+map.radius+16} className="nm-count" textAnchor="middle">{col.size.toLocaleString()}{col.size===1?' value':' values'}</text>
            </g>;
          })}
        </svg>
      </div>
    </div>
    <div className="nm-info">{description|| (map.edges.some(e=>e.count>1)?'Groups show the strongest link. Select a layer to inspect its values.':'Select a line for its weight or a neuron for its bias. Gray lines show data flow.')}</div>
    <div className="nm-tools nm-zoom">
      <button aria-label="Zoom out" onClick={()=>zoomBy(-0.25)}>−</button>
      <button title="Reset zoom" onClick={()=>scale(1)}>{Math.round(zoom*100)}%</button>
      <button aria-label="Zoom in" onClick={()=>zoomBy(0.25)}>+</button>
      {current.size>map.cap&&current.full&&<>
        <button onClick={()=>windowAt(page===null?0:null)}>{page===null?'Individual units':'Group units'}</button>
        {page!==null&&<input type="range" aria-label="First unit" min="0" max={current.size-map.cap} value={page} onChange={e=>windowAt(+e.target.value)}/>}
      </>}
      <button onClick={onLens}>Inside layer ↗</button>
    </div>
  </section>;
}
