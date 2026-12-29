import {program} from './advancedExamples';
import type {AstBlock,WorkspaceState} from './interpreter';
import {exportModule} from './moduleFile';
import {makeNode} from './networkEdit';
import {setArg} from './blueprint';

export const architectureModules = {
  'Transformer encoder':'Pre-normalization, self-attention, GELU and two residual paths.',
  'Transformer decoder':'Masked self-attention with a separate memory input for cross-attention.',
  'Feed forward':'Expand the feature width and project it back after GELU.',
  'Patch embedding':'Turn non-overlapping pixel patches into a sequence of embeddings.',
  'Convolutional embedding':'Project each patch with a strided convolution, then flatten the grid.',
  'Classification head':'Normalize the sequence and classify the first token.',
  'Segmentation head':'Predict pixel classes and restore the spatial grid.',
  'Reconstruction head':'Predict each patch and reassemble the image.',
  'Attention pooling':'Compute a learned score for each token, normalize and sum.',
  'Residual block':'Add a nonlinear feature projection back to its input.',
  'Window attention':'Attend inside separate windows, then add a residual path.',
  'Custom attention':'Edit the Q, K and V projections, heads, similarity, softmax and output.',
  'CLS token':'Create an explicit learned vector and prepend it to a sequence.',
} as const;
export type ArchitectureModule=keyof typeof architectureModules;

/** Build portable definitions out of the same operations available in Blocks. */
export function architectureModule(name:ArchitectureModule){
  const {op,number:n,get,set,text,workspace}=program('recipe');
  const body:AstBlock[]=[];
  const image=['Patch embedding','Convolutional embedding','Window attention'].includes(name);
  const decoder=name==='Transformer decoder';
  const shapes=image?[[8,8,1]]:decoder?[[4,8],[6,8]]:[[16,8]];
  if(name==='Window attention')shapes[0][2]=8;
  const source=(id:string)=>id==='input'||id==='memory'?op('module_port',{},{INDEX:id==='input'?1:2}):get(id);
  const setting=(key:string,initial:number)=>op('module_setting',{DEFAULT:n(initial)},{KEY:key});
  const width=()=>op('module_width');
  const heads=()=>setting('heads',2);
  const add=(id:string,value:AstBlock)=>{
    body.push(set(id,value));
    return id;
  };
  const layer=(id:string,type:string,from:string,args:Record<string,AstBlock>={},fields:Record<string,unknown>={},other?:string)=>{
    let LAYER=makeNode(type).op;
    for(const [k,v] of Object.entries(args))LAYER=setArg(LAYER,k,v);
    LAYER.fields={...LAYER.fields,...fields};
    const SOURCE=other?op('graph_pair',{A:source(from),B:source(other)}):source(from);
    return add(id,op('graph_apply',{LAYER,SOURCE}));
  };
  const residual=(id:string,x:string,y:string)=>add(id,op('graph_merge',{A:source(x),B:source(y)},{OP:'add'}));
  const project=(id:string,x:string,units=width())=>layer(id,'linear',x,{UNITS:units});
  const ffn=(x:string)=>{
    const wide=project('expanded',x,setting('hidden',32));
    const act=layer('gelu','gelu',wide);
    const hidden=layer('drop hidden','dropout',act,{RATE:setting('dropout',.1)});
    return project('projection',hidden);
  };
  const patch=()=>({PH:setting('patchHeight',2),PW:setting('patchWidth',2)});
  const full=()=>({...patch(),HEIGHT:setting('height',8),WIDTH:setting('width',8)});
  function attention(x:string,causal:boolean) {
    const split=(path:string)=>layer(path+' heads','op_split_heads',project(path,x),{HEADS:heads()});
    const q=split('query'), k=split('key'), v=split('value');
    const scores=layer('scores','op_similarity',q,{},{METRIC:'scaled'},k);
    const p=causal?layer('attention','op_masked_softmax',scores,{}, {},layer('causal mask','op_pattern',scores)):
      layer('attention','op_softmax',scores,{AXIS:n(-1)});
    const mix=layer('weighted values','op_matmul',p,{}, {},v);
    return project('context',layer('merged','op_merge_heads',mix));
  }
  let result='input';
  switch(name){
    case 'Transformer encoder':case 'Transformer decoder':{
      const normalized=layer('normalized','layernorm','input');
      const context=decoder?attention(normalized,true):layer('context','multihead_attention',normalized,{HEADS:heads()});
      let skip=residual('first skip','input',layer('drop attention','dropout',context,{RATE:setting('dropout',.1)}));
      if(decoder){
        const q=layer('cross query','layernorm',skip);
        const cross=add('cross context',op('graph_attention',{Q:get(q),K:source('memory'),V:source('memory'),
          LAYER:op('multihead_attention',{HEADS:heads()})}));
        skip=residual('cross skip',skip,cross);
      }
      const mlp=ffn(layer('mlp input','layernorm',skip));
      result=residual('output',skip,layer('drop projection','dropout',mlp,{RATE:setting('dropout',.1)}));
      break;
    }
    case 'Feed forward':result=ffn('input');break;
    case 'Patch embedding':result=project('embeddings',layer('patches','patchify','input',patch()),setting('embedding',8));break;
    case 'Convolutional embedding':{
      const grid=layer('patch grid','conv2d','input',{KERNEL:setting('patch',2),STRIDE:setting('patch',2),FILTERS:setting('embedding',8)},{PADDING:'valid'});
      result=layer('tokens','grid_to_tokens',grid);break;
    }
    case 'Classification head':
      result=project('logits',layer('class token','select_token',layer('norm','layernorm','input')),setting('classes',10));break;
    case 'Segmentation head':case 'Reconstruction head':{
      const segmentation=name==='Segmentation head';
      const area=op('dimension',{A:setting('patchHeight',2),B:setting('patchWidth',2)},{NAME:'area',MODE:'multiply'});
      const channels=segmentation?setting('classes',2):setting('channels',1);
      const features=project('predicted patches','input',op('dimension',{A:area,B:channels},{NAME:'pixels',MODE:'multiply'}));
      result=layer('pixels','unpatchify',features,full());break;
    }
    case 'Attention pooling':{
      const a=layer('weights','op_softmax',project('logits','input',n(1)),{AXIS:n(0)});
      const weighted=layer('weighted','op_binary','input',{},{OP:'multiply'},a);
      result=layer('pooled','op_reduce',weighted,{AXIS:n(0)},{OP:'sum'});break;
    }
    case 'Residual block':result=residual('residual','input',project('branch',layer('active','gelu',project('hidden','input'))));break;
    case 'Window attention':result=residual('output','input',layer('windows','window_attention','input',{...patch(),HEADS:heads(),SHIFT:setting('shift',0)}));break;
    case 'Custom attention':result=attention('input',false);break;
    case 'CLS token':{
      const token=layer('class vector','op_parameter','input',{SHAPE:text('1, in')},{NAME:'cls',INIT:'normal'});
      result=add('tokens',op('graph_concat',{A:get(token),B:source('input'),AXIS:n(0)}));break;
    }
  }
  const last=body.pop()!;
  const output=(last.inputs!.VALUE as {block:AstBlock}).block;
  body.forEach((s,i)=>{if(body[i+1])s.next={block:body[i+1]}});
  const def={...op('module_define',{BODY:body[0],RESULT:output},{NAME:name,INPUTS:shapes.length,OUTPUTS:1,
    LABELS:decoder?'tokens,memory':image?'image':'tokens',RETURNS:result,DEFAULT_WIDTH:0,DESCRIPTION:architectureModules[name]}),
    data:'gf-module:'+JSON.stringify({shapes})};
  const state:WorkspaceState={variables:workspace().variables,blocks:{languageVersion:0,blocks:[def]}};
  return exportModule(state,name);
}
