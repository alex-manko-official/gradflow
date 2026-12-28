import { program } from './advancedExamples';
import type { AstBlock } from './interpreter';
import type { ExampleInfo } from './examples';

function tools(prefix:string){
  const p=program(prefix);
  const {text,number:n,op,set,get}=p;
  const input=(name:string,shape:string)=>set(name,op('graph_input',{SHAPE:text(shape)}));
  const pair=(a:string,b:string)=>op('graph_pair',{A:get(a),B:get(b)});
  const apply=(name:string,LAYER:AstBlock,from:string|AstBlock)=>set(name,op('graph_apply',{LAYER,SOURCE:typeof from==='string'?get(from):from}));
  const model=(INPUTS:AstBlock,OUTPUTS:AstBlock)=>set('model',op('graph_model',{INPUTS,OUTPUTS}));
  const head=(index=1)=>op('predict_head',{MODEL:get('model'),X:get('samples'),INDEX:n(index)});
  const matrix=(title:string,name:string)=>op('visual_matrix',{TITLE:text(title),MATRIX:get(name)});
  return {...p,input,pair,apply,model,head,matrix,n};
}

function autoencoder(){
  const {op,set,get,tensor,dense,input,apply,model,head,matrix,train,workspace,print,text}=tools('codec');
  return workspace(
    print(text('Compress four values into two. Compare the input and reconstruction in Visuals.')),
    set('samples',tensor([[0,0,0,0],[0,1,1,0],[1,0,0,1],[1,1,1,1]])),set('targets',get('samples')),
    input('source','4'),apply('compress',dense(2),'source'),apply('code',op('tanh'),'compress'),
    apply('decode',dense(4),'code'),apply('reconstruction',op('sigmoid'),'decode'),
    model(get('source'),get('reconstruction')),...train('mse',90,4),
    set('restored',head()),matrix('Original','samples'),matrix('Reconstruction','restored'),print(get('restored')),
  );
}
function unet(){
  const {op,set,get,input,apply,model,head,train,workspace,print,text,n}=tools('unet');
  const data=(MODE:string)=>op('shape_pairs',{COUNT:n(12),SIZE:n(8),SEED:n(7)},{MODE});
  const conv=(filters:number,kernel=3)=>op('conv2d',{FILTERS:n(filters),KERNEL:n(kernel),STRIDE:n(1)},{PADDING:'same',BIAS:true});
  const plot=(title:string,name:string,MODE='map')=>op('visual_heatmap',{TITLE:text(title),
    MATRIX:op('pixel_map',{DATA:get(name),INDEX:n(1),...(MODE==='errors'?{LABELS:get('targets')}:{})},{MODE})});
  return workspace(
    print(text('Segment circles and squares. Open Visuals to compare the prediction, label and pixel errors.')),
    set('samples',data('images')),set('targets',data('labels')),input('source','8, 8, 1'),
    apply('features',conv(4),'source'),apply('skip',op('relu'),'features'),
    apply('down',op('maxpool2d',{SIZE:n(2),STRIDE:n(2)},{PADDING:'valid'}),'skip'),
    apply('middle',conv(6),'down'),apply('code',op('relu'),'middle'),
    apply('up',op('up2d',{SCALE:n(2)},{METHOD:'nearest'}),'code'),
    set('joined',op('graph_concat',{A:get('skip'),B:get('up'),AXIS:n(-1)})),
    apply('decode',conv(4),'joined'),apply('decoded',op('relu'),'decode'),
    apply('pixels',conv(2,1),'decoded'),model(get('source'),get('pixels')),
    ...train('crossentropy',12,6),set('predictions',head()),
    plot('Input','samples'),plot('Expected','targets'),plot('Predicted','predictions'),plot('Errors','predictions','errors'),
  );
}
function transformer(){
  const {op,set,get,n,input,apply,pair,model,dense,train,workspace,print,text,strings}=tools('tinytext');
  const length=()=>n(6);
  const batch=(MODE:string)=>op('language_batch',{TEXTS:get('lines'),VOCABULARY:get('alphabet'),LENGTH:length()},{MODE});
  const skip=(a:string,b:string)=>op('graph_merge',{A:get(a),B:get(b)},{OP:'add'});
  const size=()=>op('vocab_size',{VOCABULARY:get('alphabet')});
  const [compile,fit]=train('crossentropy',28,6);
  return workspace(
    print(text('Learn a character cycle. Try a new prompt or increase the sampling temperature.')),
    set('lines',strings(['abcab','bcabc','cabca','abc','bca','cab'])),
    set('alphabet',op('text_dictionary',{TEXTS:get('lines')})),
    set('tokens',batch('tokens')),set('mask',batch('mask')),set('targets',batch('targets')),
    set('samples',pair('tokens','mask')),input('source','6'),input('visible','6'),
    apply('vectors',op('embedding',{VOCAB:size(),DIM:n(8)}),'source'),
    apply('encoded',op('learned_position'),'vectors'),
    apply('context',op('masked_attention',{HEADS:n(2)},{CAUSAL:true}),pair('encoded','visible')),
    set('attended',skip('encoded','context')),apply('normalized',op('layernorm'),'attended'),
    apply('hidden',dense(16),'normalized'),apply('active',op('relu'),'hidden'),apply('projection',dense(8),'active'),
    set('residual',skip('normalized','projection')),apply('final',op('layernorm'),'residual'),
    apply('scores',op('linear',{UNITS:size()}),'final'),model(pair('source','visible'),get('scores')),
    compile,op('fit_gradient',{MODEL:get('model'),CLIP:n(1),ACCUMULATE:n(1)}),fit,
    set('generated',op('generate_text',{MODEL:get('model'),VOCABULARY:get('alphabet'),PROMPT:text('a'),
      STEPS:n(12),TEMPERATURE:n(0),TOP_K:n(5),TOP_P:n(1)})),print(get('generated')),
  );
}
function multitask(){
  const {op,n,set,get,pair,head,tensor,matrix,dense,input,apply,model,workspace,print,text}=tools('tasks');
  return workspace(
    print(text('Predict a sum and classify equal vs different. Change the second loss weight to compare gradients.')),
    set('samples',tensor([[0,0],[0,1],[1,0],[1,1]])),set('sum',tensor([[0],[1],[1],[2]])),
    set('different',tensor([0,1,1,0])),set('targets',pair('sum','different')),
    input('source','2'),apply('encoder',dense(10),'source'),apply('shared',op('tanh'),'encoder'),
    apply('total',dense(1),'shared'),apply('classes',dense(2),'shared'),
    model(get('source'),pair('total','classes')),
    op('compile_network',{MODEL:get('model'),OPTIMIZER:op('optimizer_adam',{LR:n(0.05)}),
      LOSS:op('graph_pair',{A:op('loss_mse'),B:op('loss_crossentropy')})}),
    op('fit_weight',{MODEL:get('model'),INDEX:n(2),WEIGHT:n(0.7)}),
    op('train',{MODEL:get('model'),X:get('samples'),Y:get('targets'),EPOCHS:n(90),BATCH:n(4)}),
    set('sums',head(1)),set('probabilities',head(2)),matrix('Sum','sums'),matrix('Equal / different','probabilities'),
    print(get('sums')),print(get('probabilities')),
  );
}
export const WORKSHOP_EXAMPLES:ExampleInfo[]=[
  {id:'autoencoder',name:'Autoencoder',blurb:'Compress four features into two and reconstruct the input.',workspace:autoencoder},
  {id:'mini-unet',name:'Mini U-Net',blurb:'Label every pixel with an encoder, a skip connection and a decoder.',workspace:unet},
  {id:'mini-transformer',name:'Mini Transformer',blurb:'Train a causal character model and generate text one token at a time.',workspace:transformer},
  {id:'multi-task',name:'Multi-task Network',blurb:'Balance two objectives on a shared encoder.',workspace:multitask},
];
