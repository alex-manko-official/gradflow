import { defaultStudy, exportDataFile, previewCsv, type StudyProgram, type Table } from '@eidovel/core';
import type { StudioFile } from './fileLibrary';

export const emptyTable: Table = {kind:'table',columns:[],rows:[]};
export function sampleFile(file?: StudioFile) {
  if (!file) return {table:emptyTable};
  try {return {table:previewCsv(file.text,501)};}
  catch(e) {return {table:emptyTable,error:(e as Error).message};}
}
export function inferStudy(files:StudioFile[],roles:Partial<StudyProgram>={}) {
  const csv=files.filter(f=>f.kind==='csv' && !['result','snapshot'].includes(f.source));
  const pick=(pattern:RegExp)=>csv.find(f=>pattern.test(f.name))?.name;
  const sample=roles.sample ?? pick(/sample|template|example_submission|gender_submission/i) ?? '';
  const test=roles.test ?? pick(/test/i) ?? '';
  const train=roles.train ?? pick(/train/i) ?? csv.find(f=>f.name!==test && f.name!==sample)?.name ?? '';
  const get=(name:string)=>sampleFile(csv.find(f=>f.name===name)).table;
  const a=get(train), b=get(test), c=get(sample);
  const target=a.columns.find(x=>b.columns.length && !b.columns.includes(x) && c.columns.includes(x)) ??
    a.columns.find(x=>b.columns.length && !b.columns.includes(x) && !/id$/i.test(x)) ??
    a.columns.find(x=>/^(target|label|class|survived|transported|saleprice)$/i.test(x)) ?? a.columns.at(-1) ?? '';
  const id=b.columns.find(x=>x!==target && c.columns[0]===x) ??
    b.columns.find(x=>/^(id|filename|image|file)$/i.test(x) || /(?:[_ -]id|Id|ID)$/.test(x)) ?? '';
  const y=a.rows.map(r=>r[a.columns.indexOf(target)]).filter(x=>x!=null);
  const count=new Set(y).size;
  const regression=y.every(x=>Number.isFinite(Number(x))) && (count>Math.max(15,y.length*.2) || /saleprice|price$/i.test(target));
  const pixels=a.columns.length>256;
  const multi=c.columns.length>2;
  const s:StudyProgram={...defaultStudy,train,test,sample,id,target,result:'submission.csv',
    model:pixels && !regression ? 'SGD' : 'Random forest',output:regression?'Values':multi?'All classes':'Labels',
    split:regression?'K-fold':'Stratified',metric:regression ? (/saleprice/i.test(target)?'RMSLE':'RMSE') : multi?'Log loss':'Accuracy'};
  return s;
}

/** One local folder with train/<class>/<file> and test/<file>. Only RGB values enter the project. */
export async function pictureTables(files:File[], progress:(message:string)=>void) {
  const images=files.filter(f=>/\.(jpe?g|png|webp|bmp)$/i.test(f.name));
  const names=Array.from({length:192},(_,i)=>'rgb'+i);
  const train:Table={kind:'table',columns:['filename',...names,'label'],rows:[]};
  const test:Table={kind:'table',columns:['filename',...names],rows:[]};
  const canvas=document.createElement('canvas');
  canvas.width=canvas.height=8;
  const ctx=canvas.getContext('2d',{willReadFrequently:true})!;
  const labels=new Set<string>(), ids=new Set<string>();
  for (const [i,file] of images.entries()) {
    const parts=file.webkitRelativePath.split('/').slice(1);
    const training=parts[0]?.toLowerCase()==='train';
    if (training ? parts.length!==3 : parts[0]?.toLowerCase()!=='test' || parts.length!==2) continue;
    if (train.rows.length>=10000 || test.rows.length>=10000) throw new Error('Use up to 10,000 images per set.');
    if (i%10===0) progress('Reading image '+(i+1)+' of '+images.length);
    const image=await createImageBitmap(file,{resizeWidth:8,resizeHeight:8,resizeQuality:'high'});
    ctx.clearRect(0,0,8,8);
    ctx.drawImage(image,0,0,8,8);
    image.close();
    const rgb=Array.from(ctx.getImageData(0,0,8,8).data).filter((_,j)=>j%4!==3);
    if (training) {
      labels.add(parts[1]);
      train.rows.push([file.name,...rgb,parts[1]]);
    } else {
      if (ids.has(file.name)) throw new Error('Use distinct test filenames.');
      ids.add(file.name);test.rows.push([file.name,...rgb]);
    }
  }
  if (labels.size<2 || !test.rows.length) throw new Error('Choose a folder with train/<class>/ images in two or more classes and test/ images.');
  return [train,test].map((t,i)=>({name:i?'images-test.csv':'images-train.csv',text:exportDataFile(t,'csv')}));
}
