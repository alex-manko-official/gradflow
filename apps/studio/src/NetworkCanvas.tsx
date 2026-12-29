import { useEffect, useLayoutEffect, useRef, useState, type PointerEvent } from 'react';
import { inputNode, opKey, ports, type NetworkCheck, type NetworkPlan, type NetworkNode } from '@gradflow/core';

type Point = {x:number; y:number};
const W=206, H=78, stride=118, left=44;
export const shapeText=(shape:number[]|null|undefined)=> shape ? '[' + shape.join(' × ') + ']' : '?';
export const tens=(p:number|null)=>p===null?'?':p.toLocaleString('en-US');

export function networkColor(type:string) {
  if (type==='graph_input') return '#205da8';
  if (/^graph_|component/.test(type)) return '#a24870';
  if (/^(relu|leaky_relu|softmax|gelu|elu|sigmoid|tanh|formula_activation)$/.test(type)) return '#854397';
  if (/patch|grid|window/.test(type))return '#367593';
  if (/token|rope|attention|encoding|lstm|gru|rnn|embedding/.test(type)) return '#40736f';
  if (/pool|conv|reshape|flatten/.test(type)) return '#3b768c';
  return '#5144b8';
}

interface Props {
  plan:NetworkPlan;
  check:NetworkCheck;
  selected?:string;
  marked?:string[];
  mark?:(id:string)=>void;
  layout?:(id:string,point:Point)=>void;
  suggest?:(id:string)=>void;
  select:(id:string)=>void;
  inspect:()=>void;
  connect:(from:string,to:string,port:number)=>void;
  insert:(type:string,component?:string,at?:string)=>void;
  disabled:boolean;
  link:string;
  setLink:(id:string)=>void;
  focusId?:{id:string};
}
export function NetworkCanvas({plan,check,selected,marked,mark,layout,suggest,select,inspect,connect,insert,disabled,link,setLink,focusId}:Props) {
  const view=useRef<HTMLDivElement>(null);
  const surface=useRef<HTMLDivElement>(null);
  const [viewport,setViewport]=useState(560);
  const [zoom,setZoom]=useState(1);
  const [positions,move]=useState<Record<string,Point>>({});
  const [cursor,setCursor]=useState<Point>();
  const drag=useRef<{mode:'wire'|'move'|'pan'; start:Point; origin:Point; id:string}>();
  useLayoutEffect(()=>{
    const box=view.current!;
    const obs=new ResizeObserver(()=>setViewport(box.clientWidth));
    obs.observe(box); setViewport(box.clientWidth);
    return ()=>obs.disconnect();
  },[]);
  const levels:NetworkNode[][]=[];
  const loc=new Map<string,Point>();
  plan.nodes.forEach(n => (levels[check.details.get(n.id)!.depth]??=[]).push(n));
  const cols=levels.reduce((max,row)=>Math.max(max,row.length),1);
  const minWidth=left*2+cols*(W+44)-44;
  const width=Math.max(viewport/zoom-1,minWidth);
  for (const row of levels) {
    if (!row) continue;
    const center=(n:NetworkNode)=>n.parents.reduce((s,id)=>s+(loc.get(id)?.x??0),0)/(n.parents.length||1);
    row.sort((a,b)=>center(a)-center(b));
    row.forEach((n,i)=>loc.set(n.id,positions[n.id] ?? n.position ?? {
      x:(width-row.length*(W+44)+44)/2+i*(W+44),
      y:32+check.details.get(n.id)!.depth*stride,
    }));
  }
  const totalW=[...loc.values()].reduce((v,p)=>Math.max(v,p.x+W+30),width);
  const totalH=[...loc.values()].reduce((v,p)=>Math.max(v,p.y+H+70),120);
  useEffect(()=>{
    if (!focusId || !view.current) return;
    const p=loc.get(focusId.id);
    if (p) view.current.scrollTo({left:Math.max(0,(p.x+W/2)*zoom-viewport/2),
      top:Math.max(0,(p.y+H/2)*zoom-view.current.clientHeight/2),behavior:'smooth'});
  },[focusId]);
  useEffect(()=>{
    const cancel=(e:KeyboardEvent)=>{if(e.key==='Escape' && link){e.preventDefault();e.stopPropagation();setLink('');setCursor(undefined);}};
    document.addEventListener('keydown',cancel,true);
    return ()=>document.removeEventListener('keydown',cancel,true);
  },[link]);
  function local(e:PointerEvent):Point {
    const box=surface.current!.getBoundingClientRect();
    return {x:(e.clientX-box.left)/zoom,y:(e.clientY-box.top)/zoom};
  }
  const begin=(e:PointerEvent,mode:'wire'|'move'|'pan',id='')=>{
    if (e.button!==0) return;
    e.stopPropagation();
    const box=view.current!;
    const start={x:e.clientX,y:e.clientY};
    const origin=mode==='pan'?{x:box.scrollLeft,y:box.scrollTop}:loc.get(id)!;
    drag.current={mode,start,id,origin};
    if (mode==='wire') {setLink(id);setCursor(local(e));}
    if (mode==='move' && !e.shiftKey) select(id);
    if (mode==='pan') setLink('');
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
  };
  const motion=(e:PointerEvent)=>{
    const d=drag.current;
    if (!d) return;
    const x=e.clientX-d.start.x,y=e.clientY-d.start.y;
    if (d.mode==='pan') view.current?.scrollTo(d.origin.x-x,d.origin.y-y);
    if (d.mode==='move' && Math.abs(x)+Math.abs(y)>3) {
      move(prev=>({...prev,[d.id]:{x:Math.max(14,d.origin.x+x/zoom),y:Math.max(20,d.origin.y+y/zoom)}}));
    }
    if (d.mode==='wire') setCursor(local(e));
  };
  function finish(e:PointerEvent) {
    const d=drag.current;
    drag.current=undefined; setCursor(undefined);
    if (d?.mode==='move' && Math.abs(e.clientX-d.start.x)+Math.abs(e.clientY-d.start.y)<=3) inspect();
    if(d?.mode==='move' && !disabled && positions[d.id] && Math.abs(e.clientX-d.start.x)+Math.abs(e.clientY-d.start.y)>3){
      layout?.(d.id,positions[d.id]);
      move({});
    }
    if (d?.mode==='wire') {
      const pin=document.elementFromPoint(e.clientX,e.clientY)?.closest<HTMLElement>('[data-inlet]');
      if (pin?.dataset.inlet) connect(d.id,pin.dataset.inlet,Number(pin.dataset.port));
      else if(Math.abs(e.clientX-d.start.x)+Math.abs(e.clientY-d.start.y)>6)suggest?.(d.id);
    }
  }
  const edge=(from:Point,to:Point,offset:number,skip:boolean)=>{
    const x=from.x+W/2,y=from.y+H,end=to.x+offset;
    if (skip || to.y<y) {
      const rail=from.x+W/2<=width/2?Math.max(8,Math.min(from.x,to.x)-27):Math.max(from.x,to.x)+W+27;
      return 'M'+x+','+y+' C'+x+','+(y+22)+' '+rail+','+y+' '+rail+','+(y+26)+' L'+rail+','+(to.y-26)+' C'+rail+','+to.y+' '+end+','+(to.y-26)+' '+end+','+to.y;
    }
    const mid=(to.y+y)/2;
    return 'M'+x+','+y+' C'+x+','+mid+' '+end+','+mid+' '+end+','+to.y;
  };
  const inlet=(count:number,i:number)=>W*(i+1)/(count+1);
  const drop=(e:React.DragEvent,at?:string)=>{
    const transfer=e.dataTransfer.getData('application/gradflow-layer');
    if (!transfer || disabled) return;
    e.preventDefault();e.stopPropagation();
    const [type,component]=JSON.parse(transfer);
    insert(type,component,at);
  };
  return <div className="network-canvas">
    <div className="network-view" ref={view} onPointerMove={motion} onPointerUp={finish}
      onPointerCancel={()=>{drag.current=undefined;setCursor(undefined);setLink('');}}
      onDragOver={e=>e.preventDefault()} onDrop={e=>drop(e)}>
      <div style={{width:totalW*zoom,height:totalH*zoom,overflow:'hidden',minHeight:'100%'}} onPointerDown={e=>begin(e,'pan')}>
        <div className="network-surface" ref={surface} style={{width:totalW,height:totalH,transform:'scale('+zoom+')'}}>
          <svg width={totalW} height={totalH} className="network-paths" aria-hidden="true">
            {plan.nodes.map(n=>n.parents.map((id,i)=>{
              const a=loc.get(id), b=loc.get(n.id)!;
              if(!a) return null;
              const active=id===selected || n.id===selected;
              const skip=check.details.get(n.id)!.depth-check.details.get(id)!.depth>1;
              return <path key={n.id+i} d={edge(a,b,inlet(n.parents.length,i),skip)}
                stroke={check.details.get(n.id)?.error?'var(--red)':active?'var(--accent)':skip?'#a23165':'#71829c'}
                strokeWidth={active?2.3:1.55} fill="none"/>;
            }))}
            {link && cursor && loc.has(link) && <path d={edge(loc.get(link)!,cursor,0,false)} stroke="var(--accent)" strokeWidth="2" fill="none" strokeDasharray="5 3"/>}
          </svg>
          {plan.nodes.map((n,i)=>{
            const p=loc.get(n.id)!, info=check.details.get(n.id)!;
            const output=plan.outputs.indexOf(n.id),input=inputNode(n);
            const color=networkColor(opKey(n));
            const label=info.name;
            return <div key={n.id} data-node-id={n.id} className={'network-node'+(selected===n.id?' selected':'')+(marked?.includes(n.id)?' marked':'')+(info.error?' invalid':'')}
              style={{left:p.x,top:p.y,width:W,height:H,'--node-color':color} as React.CSSProperties}
              onDragOver={e=>e.preventDefault()} onDrop={e=>drop(e,n.id)}>
              <button type="button" className="node-body" aria-label={'Select '+label} aria-pressed={selected===n.id}
                title={info.error ?? label} onPointerDown={e=>begin(e,'move',n.id)}
                onClick={e=>{if(e.shiftKey&&mark&&!input&&!disabled)mark(n.id);else select(n.id);if(!e.detail)inspect();}}>
                <span className="node-role">{input?'Input '+(plan.nodes.filter(inputNode).indexOf(n)+1):'Layer '+(check.order.filter(o=>!inputNode(o)).indexOf(n)+1)}
                  {output>=0?<b>Out {output+1}</b>:(n.group||n.caption)&&<em>{n.group?.name??n.caption}</em>}</span>
                <strong>{marked?.includes(n.id)?'✓ ':''}{label}</strong>
                <small>{info.results&&info.results.length>1?info.results.length+' outputs':shapeText(info.shape)}{!input && ' · '+tens(info.params)+' params'}</small>
              </button>
              {ports(n).map((text,j)=><button key={j} className={'net-port net-in'+(!n.parents[j]?' open':'')+(link && link!==n.id?' available':'')}
                style={{left:inlet(ports(n).length,j)}} type="button" disabled={disabled}
                aria-label={'Connect '+text+' of '+label} data-inlet={n.id} data-port={j}
                onPointerDown={e=>e.stopPropagation()}
                onClick={e=>{ e.stopPropagation(); if (link) connect(link,n.id,j); else select(n.id);}}
                title={link?'Connect here':'Select a source output first'}>{ports(n).length>1?text:''}</button>)}
              <button type="button" className={'net-port net-out'+(link===n.id?' active':'')} disabled={disabled}
                aria-label={'Output of '+label} title="Connect to another layer"
                onPointerDown={e=>begin(e,'wire',n.id)} onClick={e=>{if(!e.detail)setLink(n.id);}} />
            </div>;
          })}
        </div>
      </div>
    </div>
    <div className="net-zoom">
      <button title="Zoom out" onClick={()=>setZoom(z=>Math.max(0.35,z-0.1))}>−</button>
      <button title="Fit network" onClick={()=>{move({});setZoom(Math.max(0.35,Math.min(1,viewport/minWidth,(view.current?.clientHeight??600)/(levels.length*stride+50))));view.current?.scrollTo(0,0);}}>Fit</button>
      <button title="Zoom in" onClick={()=>setZoom(z=>Math.min(1.7,z+0.1))}>+</button>
      <button title="Reset layout and scale" onClick={()=>{move({});setZoom(1);view.current?.scrollTo(0,0);}}>{Math.round(zoom*100)}%</button>
    </div>
  </div>;
}
