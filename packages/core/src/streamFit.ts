import * as tf from '@tensorflow/tfjs-core';
import type { LayersModel } from '@tensorflow/tfjs-layers';
import { GradflowError, type Model } from './ir';
import { asArray } from './graph';
import type { ImageLoader } from './imageLoader';
import { objective, scoreBatch } from './objectives';

/** Lazy, single-head image classification. Only the current batch and accumulated
 * gradients are resident. The final short batch contributes its actual sample count. */
export async function streamEpoch(loader:ImageLoader, model:Model, seq:LayersModel, epoch:number,
  part:'train'|'validation', id?:string, progress?:(batch:number,total:number)=>void) {
  const update=part==='train';
  const params=[...new Set(seq.trainableWeights.map(w=>w.read() as tf.Variable))];
  if(update&&!params.length)throw new GradflowError('This model has no trainable parameters.',{blockId:id});
  const total=loader.batches(part), accumulation=Math.min(total,model.training?.accumulate??1);
  let rows=0,loss=0,hits=0;
  let sums:tf.Tensor[]|undefined;
  try {
    for(let b=0;b<total;b++){
      const batch=await loader.read(part,b,epoch);
      const n=batch.images.shape[0];
      const window=Math.floor(b/accumulation)*accumulation;
      const count=Math.min(loader.counts[part]-window*loader.batchSize,accumulation*loader.batchSize);
      const previous=sums;
      const result=tf.tidy(()=>{
        const x=tf.tensor(batch.images.data,[...batch.images.shape],'float32');
        const y=tf.tensor(batch.distributions.data,[...batch.distributions.shape],'float32');
        let gradients:tf.Tensor[]=[];
        if(update){
          const {grads}=tf.variableGrads(()=>objective(model,[y],asArray(seq.apply(x,{training:true}) as tf.Tensor|tf.Tensor[]),[count]),params);
          gradients=params.map((p,i)=>{
            const g=grads[p.name];
            if(!g)throw new GradflowError('A parameter has no gradient. Check its path to the output.',{blockId:id});
            return previous?tf.add(previous[i],g):g;
          });
          if((b+1)%accumulation===0||b+1===total) {
            seq.optimizer.applyGradients(params.map((p,i)=>({name:p.name,tensor:gradients[i]})));
            gradients=[];
          }
        }
        const metrics=scoreBatch(model,seq,[x],[y],n);
        return {...metrics,gradients};
      });
      if(previous)tf.dispose(previous);
      sums=result.gradients.length?result.gradients:undefined;
      rows+=n;loss+=result.loss*n;hits+=result.acc*n;
      if(update)progress?.(b+1,total);
      if(!Number.isFinite(loss))throw new GradflowError('Training loss is not finite. Lower the learning rate or scale the inputs.',{blockId:id});
      // Let the browser render loader progress even when all images are cached.
      if(b%8===7)await new Promise<void>(resolve=>setTimeout(resolve,0));
    }
  } finally { if(sums)tf.dispose(sums); }
  return {loss:loss/rows,acc:hits/rows};
}
