import { useState } from 'react';
import * as Blockly from 'blockly';
import { canonicalFormat, upgradeBlockTypes } from '@eidovel/core';
import { readStudioStorage } from './storage';
import {downloadFile} from './fileLibrary';
import './personalBlocks.css';
const key='eidovel:blocks:v1';
type Saved={name:string;category:string;note:string;color:string;block:Blockly.serialization.blocks.State};
export function myBlocks():Saved[]{
  try{
    const items=JSON.parse(readStudioStorage(key)??'[]');
    if (!Array.isArray(items)) return [];
    for (const item of items) upgradeBlockTypes(item?.block);
    return items.filter(s=>s&&Object.hasOwn(Blockly.Blocks,s.block?.type)&&typeof s.name==='string');
  }catch{return []}
}
function check(item:Saved){
  if(typeof item.name!=='string'||!item.name.trim()||item.name.length>80||typeof item.note!=='string'||
    typeof item.category!=='string'||!/^#[0-9a-f]{6}$/i.test(item.color))throw new Error('Choose a block from your Eidovel library.');
  let count=0;
  const visit=(b:Blockly.serialization.blocks.State,d=0)=>{
    if(!b||++count>1000||d>128||!Object.hasOwn(Blockly.Blocks,b.type))throw new Error('Invalid or unsupported block in this file.');
    for(const input of Object.values(b.inputs??{})){
      if(input.block)visit(input.block,d+1);
      if(input.shadow)visit(input.shadow,d+1);
    }
    if(b.next?.block)visit(b.next.block,d+1);
  };
  visit(item.block);
}
export function registerShelf(ws:Blockly.WorkspaceSvg,open:(block?:Blockly.Block)=>void){
  ws.registerButtonCallback('GF_MANAGE',()=>open());
  ws.registerToolboxCategoryCallback('GF_SHELF',()=>{
    const items=myBlocks();
    return [{kind:'button',text:'Manage & import…',callbackkey:'GF_MANAGE'},
      ...(!items.length?[{kind:'label',text:'Right-click a block to save it.'}]:[]),
      ...items.flatMap(s=>[{kind:'label',text:s.category+' · '+s.name},{kind:'block',...s.block}])];
  });
  const registry=Blockly.ContextMenuRegistry.registry;
  const id='gf_personal_'+ws.id;
  registry.register({id,scopeType:Blockly.ContextMenuRegistry.ScopeType.BLOCK,weight:3,displayText:'Save to My blocks…',
    preconditionFn:({block})=>block&&block.workspace===ws&&!block.isShadow()&&block.type!=='eidovel_when_clicked'?'enabled':'hidden',
    callback:({block})=>open(block)});
  return ()=>registry.unregister(id);
}
export function PersonalBlocks({source,close}:{source:Blockly.Block|null;close:()=>void}){
  const [items,set]=useState(myBlocks),[error,warn]=useState('');
  const [name,rename]=useState(source?.toString(36)??'');
  const [category,group]=useState('Custom'),[note,describe]=useState(''),[color,tint]=useState('#675792');
  function change(next:Saved[]){
    try{localStorage.setItem(key,JSON.stringify(next));set(next);warn('');return true;}
    catch{warn('Browser storage is full. Download your blocks before removing entries.');return false;}
  }
  function save(item:Saved){
    check(item);
    if(items.some(s=>s.name===item.name))throw new Error('This name is already in My blocks.');
    if(change([...items,item])&&source)close();
  }
  return <dialog className="personal-blocks" ref={d=>{if(d&&!d.open)d.showModal()}} onCancel={close}>
    <header><strong>My blocks</strong><button onClick={close}>Close</button></header>
    {source?<form onSubmit={e=>{
      e.preventDefault();
      try{
        const block=Blockly.serialization.blocks.save(source,{addCoordinates:false,addInputBlocks:true,addNextBlocks:false,doFullSerialization:true,saveIds:false});
        if(!block)throw new Error('This block cannot be saved.');
        save({block,name:name.trim(),color,note,category:category.trim()||'Custom'});
      }catch(e){warn((e as Error).message)}
    }}>
      <p>Save a copy with its input blocks on this device. Use Network → Modules for branches with definitions and dependencies.</p>
      <label>Name<input value={name} onChange={e=>rename(e.target.value)} required maxLength={80}/></label>
      <label>Category<input value={category} onChange={e=>group(e.target.value)} maxLength={40}/></label>
      <label>Description<input value={note} onChange={e=>describe(e.target.value)} maxLength={180}/></label>
      <label>Label color<input type="color" value={color} onChange={e=>tint(e.target.value)}/></label>
      <button>Save block</button>
    </form>:<>
      <p>Drag saved blocks from the My blocks category in any project on this device.</p>
      {items.map(item=><div key={item.name} style={{borderLeft:'4px solid '+item.color}}>
        <span><b>{item.name}</b> · {item.category}<small>{item.note}</small></span>
        <button onClick={()=>{
          const text=JSON.stringify({format:'eidovel.block',version:1,item});
          downloadFile({text,name:item.name.replace(/[^\w-]/g,'-')+'.eidovel.block.json',size:text.length,kind:'json',source:'result'});
        }}>Export</button>
        <button onClick={()=>change(items.filter(i=>i!==item))}>Remove</button>
      </div>)}
      <label>Import block<input type="file" accept=".json" onChange={async e=>{
        const file=e.target.files?.[0];e.target.value='';if(!file)return;
        try{
          if(file.size>2**20)throw new Error('Choose a block under 1 MiB.');
          const data=JSON.parse(await file.text());
          if(canonicalFormat(data?.format)!=='eidovel.block'||data.version!==1)throw new Error('Choose a Eidovel block file.');
          upgradeBlockTypes(data.item?.block);
          save(data.item);
        }catch(e){warn((e as Error).message)}
      }}/></label>
    </>}
    {error&&<p role="alert">{error}</p>}
  </dialog>
}
