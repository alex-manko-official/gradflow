import { useEffect, useRef } from 'react';
import type * as Blockly from 'blockly';
import type { NetworkCheck } from '@gradflow/core';
import { shapeText } from './NetworkCanvas';

/** HTML overlay, independent of Blockly layout and workspace serialization. */
export default function ShapeBadges({workspace,checks,open}:{
  workspace:Blockly.WorkspaceSvg; checks:NetworkCheck[]; open:()=>void;
}) {
  const box=useRef<HTMLDivElement>(null);
  useEffect(()=>{
    const host=box.current!;
    const marked:Element[]=[];
    const rows=checks.flatMap(check=>check.order.flatMap(n=>{
      if (!n.source) return [];
      const b=workspace.getBlockById(n.source);
      if (!b || b.isInFlyout || b.isDisposed()) return [];
      const root=b.getSvgRoot();
      const info=check.details.get(n.id)!;
      if (!info.shape && !info.error) return [];
      const el=document.createElement('span');
      const from=n.parents.map(id=>shapeText(check.details.get(id)?.shape)).join(' + ');
      el.textContent=(info.error?'! ':'')+(from?from+' → ':'')+shapeText(info.shape);
      if (info.error) {
        root.classList.add('gf-incompatible');marked.push(root);
        el.className='warn';el.title=[info.error,info.hint].filter(Boolean).join(' ');
        el.onclick=open;
      }
      host.appendChild(el);
      // The layer reporter is often nested between other inputs of the same
      // statement. Put the badge beyond the outer block's entire outline.
      let outer=b;
      while (outer.outputConnection && outer.getParent()) outer=outer.getParent()!;
      const wrapper=outer.getSvgRoot();
      return [{el,root:root.querySelector(':scope > .blocklyPath')??root,
        outline:wrapper.querySelector(':scope > .blocklyPath')??wrapper}];
    }));
    let frame=0;
    const paint=()=>{
      frame=0;
      const rect=host.getBoundingClientRect();
      const targets=rows.map(({root,outline,el})=>({bounds:root.getBoundingClientRect(),right:outline.getBoundingClientRect().right,width:el.offsetWidth}));
      let last=-100;
      const order=rows.map((_,i)=>i).sort((a,b)=>targets[a].bounds.top-targets[b].bounds.top);
      for (const i of order) {
        const {el}=rows[i], {bounds,width}=targets[i];
        const top=bounds.top-rect.top+Math.min(18,bounds.height/2)-10;
        const x=Math.max(bounds.right,targets[i].right)-rect.left+10;
        const visible=bounds.width>0 && x>0 && x+width<rect.width-8 && top>last+20 && !workspace.isDragging();
        el.style.visibility=visible?'visible':'hidden';
        if (visible) {el.style.transform='translate('+x+'px,'+top+'px)';last=top;}
      }
    };
    const update=()=>{if(!frame) frame=requestAnimationFrame(paint);};
    const observer=new ResizeObserver(update);
    observer.observe(host);workspace.addChangeListener(update);update();
    return ()=>{
      cancelAnimationFrame(frame);
      workspace.removeChangeListener(update);observer.disconnect();
      host.replaceChildren();marked.forEach(root=>root.classList.remove('gf-incompatible'));
    };
  },[workspace,checks,open]);
  return <div ref={box} className="shape-badges"/>;
}
