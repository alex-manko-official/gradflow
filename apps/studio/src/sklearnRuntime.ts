import { column, featureRows, StopSignal, type FitHost, type FitSpec, type Table } from '@eidovel/core';

// Passing one transferable buffer keeps pixel tables out of both JSON parsers.
// Keep 64-bit precision for decimal data. Text and mixed tables take the ordinary path.
type Matrix=Float32Array<ArrayBuffer>|Float64Array<ArrayBuffer>;
async function numericBuffer(table:Table,names:string[],tick:()=>Promise<void>){
  if(table.rows.length*names.length<100_000)return;
  const idx=names.map(n=>column(table,n));
  let values:Matrix=new Float32Array(table.rows.length*idx.length);
  let offset=0;
  for(let i=0;i<table.rows.length;i++){
    if(i%1024===0)await tick();
    const row=table.rows[i];
    for(const j of idx){
      const v=row[j];
      if(v!=null && typeof v!=='number')return;
      if(v!=null && values.BYTES_PER_ELEMENT===4 && Math.fround(v)!==v)values=new Float64Array(values);
      values[offset++]=v??NaN;
    }
  }
  return values;
}

let idle:Worker|undefined;
let expiry:number|undefined;

// One interpreter owns the worker until all predictions finish. Keep Python warm
// for repeat runs, clear the fitted models, and release the runtime after idle time.
export function sklearnRuntime(signal:AbortSignal,progress:(text:string)=>void,print:(text:string)=>void) {
  let worker:Worker|undefined,slot=0;
  const url=new URL(import.meta.env.BASE_URL+'sklearn/',document.baseURI).href;
  const request=<T>(op:'fit'|'predict',slot:number,payload:unknown,spec:FitSpec,matrix?:Matrix)=>new Promise<T>((resolve,reject)=>{
    if(signal.aborted)return reject(new StopSignal());
    if(!worker){
      window.clearTimeout(expiry);
      worker=idle??new Worker(new URL('./sklearn.worker.ts',import.meta.url),{type:'module'});
      idle=undefined;
      print('scikit-learn · local Python worker');
    }
    const active=worker;
    const finish=()=>{
      signal.removeEventListener('abort',cancel);
      active.onmessage=null;active.onerror=null;
    };
    const cancel=()=>{
      finish();active.terminate();worker=undefined;reject(new StopSignal());
    };
    signal.addEventListener('abort',cancel,{once:true});
    active.onmessage=({data})=>{
      finish();
      if(data.error){
        active.terminate();worker=undefined;
        reject(new Error('scikit-learn · '+data.error));
      }else resolve(data.result);
    };
    active.onerror=e=>{
      finish();active.terminate();worker=undefined;reject(new Error(e.message||'Cannot load the local scikit-learn runtime.'));
    };
    try{
      active.postMessage({op,slot,payload:JSON.stringify(payload),spec,url,matrix},matrix?[matrix.buffer]:[]);
    }catch(error){finish();reject(error);}
  });
  const fit:FitHost=async(job,tick)=>{
    const {spec,names,data,keys,labels}=job;
    await tick();
    const id=++slot;
    progress('scikit-learn · '+spec.model+(spec.cv?' · '+spec.cv.folds+' folds':' · full fit'));
    const matrix=await numericBuffer(data,names,tick);
    const {fold,oof,messages}=await request<{fold:number[];oof:number[][];messages:string[]}>('fit',id,{
      names,rows:matrix?undefined:featureRows(data,names),labels,keys,task:spec.task,
    },spec,matrix);
    await tick();
    for(const message of messages)print(spec.model+' · '+message);
    return {fold,oof,predict:async(table:Table)=>{
      progress('scikit-learn · '+spec.model+' · predicting '+table.rows.length+' rows');
      const result:number[][]=[];
      const batch=Math.max(1,Math.floor(150000/names.length));
      for(let i=0;i<table.rows.length;i+=batch) {
        await tick();
        const chunk={...table,rows:table.rows.slice(i,i+batch)};
        const values=await numericBuffer(chunk,names,tick);
        const rows=values?undefined:featureRows(chunk,names);
        const part=await request<number[][]>('predict',id,{names,rows,task:spec.task},spec,values);
        for(const row of part)result.push(row);
      }
      return result;
    }};
  };
  return {fit,dispose(){
    if(!worker)return;
    idle?.terminate();window.clearTimeout(expiry);
    worker.postMessage({op:'release'});
    idle=worker;
    worker=undefined;
    expiry=window.setTimeout(()=>{idle?.terminate();idle=undefined;},120_000);
  }};
}
