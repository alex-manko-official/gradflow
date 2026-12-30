import { useMemo, useState } from 'react';
import { blank, featureNames, type StudyProgram, type TableCell } from '@eidovel/core';
import type { StudioFile } from './fileLibrary';
import { inferStudy, sampleFile } from './studyFiles';

function distribution(values: TableCell[]) {
  const clean=values.filter(x=>!blank(x)), missing=values.length-clean.length;
  const counts=new Map<string,number>();
  for (const v of clean) counts.set(String(v),(counts.get(String(v))??0)+1);
  const number=clean.map(Number);
  if (counts.size>8 && number.every(Number.isFinite)) {
    const min=Math.min(...number),max=Math.max(...number),step=(max-min)/8;
    if (step>0 && Number.isFinite(step)) {
      const bins=Array<number>(8).fill(0);
      for(const v of number) bins[Math.min(7,Math.floor((v-min)/step))]++;
      const round=(n:number)=>String(Number(n.toPrecision(4)));
      return {missing,bars:bins.map((n,i)=>({name:round(min+i*step)+' – '+round(min+(i+1)*step),n}))};
    }
  }
  const sorted=[...counts].sort((a,b)=>b[1]-a[1]);
  const bars=sorted.slice(0,8).map(([name,n])=>({name,n}));
  if(sorted.length>8) bars.push({name:'Other values',n:sorted.slice(8).reduce((sum,x)=>sum+x[1],0)});
  return {missing,bars};
}

export default function DataPreview({files,program}:{files:StudioFile[];program?:StudyProgram}) {
  const s=useMemo(()=>program??inferStudy(files),[program,files]);
  const source=files.find(f=>f.name===s.train), test=files.find(f=>f.name===s.test);
  const table=useMemo(()=>sampleFile(source).table,[source]);
  const [picked,choose]=useState('');
  const cluster=s.model==='K-means';
  const col=table.columns.includes(picked)?picked:cluster?table.columns.find(c=>c!==s.id)??'':s.target;
  const index=table.columns.indexOf(col);
  const {bars,missing}=useMemo(()=>distribution(table.rows.map(row=>row[index])),[table,index]);
  const peak=Math.max(1,...bars.map(x=>x.n));
  const size=useMemo(()=>{
    try{return featureNames(table,cluster&&!test?table:sampleFile(test).table,s).length;}catch{return 0;}
  },[s,table,test]);
  if(!source || index<0) return <div className="empty-visuals">
    <h3>From data to predictions</h3>
    <p>Choose your training file to see the distribution of each column here. Use <strong>Run</strong> to compare models and generate a CSV.</p>
  </div>;
  return <section className="data-distribution">
    <h3>Training data</h3>
    <span>{source.name} · first {table.rows.length} rows</span>
    <label>Distribution<select value={col} onChange={e=>choose(e.target.value)}>
      {table.columns.map(c=><option key={c} value={c}>{c}{c===s.target?'  ·  Target':''}</option>)}
    </select></label>
    {bars.map(({name,n},i)=><div className="data-bin" key={i}>
      <span title={name}>{name}</span><div><i style={{width:100*n/peak+'%'}}/></div><b>{n}</b>
    </div>)}
    <p>{missing} missing · {table.rows.length-missing} observed</p>
    {!!size && <div className="data-plan">
      <strong>{s.model}{s.second!=='None'?' + '+s.second:''}</strong>
      {cluster?<><span>{size} features · {s.firstOptions?.size??3} clusters · seed {s.seed}</span>
        <p>Press <strong>Run</strong> to group similar rows and create <strong>{s.result}</strong>.</p></>:<>
      <span>{size} features · {s.metric}</span>
      <span>{s.split} · {s.folds} folds · seed {s.seed}</span>
      <p>Press <strong>Run</strong> to check held-out rows and create <strong>{s.result}</strong>.</p></>}
    </div>}
  </section>;
}
