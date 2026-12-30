import { forwardRef, useImperativeHandle, useMemo, useRef, useState } from 'react';
import { ArrowRight, Blocks, Braces, Check, ChevronLeft, ChevronRight, Download, FileSpreadsheet, FolderOpen, Image, Search, Upload } from 'lucide-react';
import { classMetrics, continuous, continuousMetrics, correlation, engines, estimators, exportStudy, featureNames,
  foldMethods, taskTypes, hasCompetitionBlocks, profile, readStudy, studyWorkspace, type Engine, type StudyProgram, type Table, type WorkspaceState } from '@eidovel/core';
import { bytes, downloadFile, uploadFile, type FileLibrary, type StudioFile } from './fileLibrary';
import { inferStudy, pictureTables, sampleFile } from './studyFiles';
import './dataWorkbench.css';

export interface DataHandle { prepare:()=>boolean; snapshot:()=>WorkspaceState|undefined }
type Props = {
  draft?:StudyProgram;setDraft:(s?:StudyProgram)=>void;
  library:FileLibrary; state:WorkspaceState; busy:boolean; apply:(state:WorkspaceState)=>void;
  example:(id:string)=>void; close:()=>void; files:()=>void; completed?:{program:StudyProgram;files:WeakSet<StudioFile>};
};
type Role='train'|'test'|'sample';
const roles: [Role,string][]=[['train','Training data'],['test','Test data'],['sample','Submission template']];
const short=(n:number|null)=>n===null?'—':Number(n.toPrecision(4)).toLocaleString('en',{maximumFractionDigits:5});
const options=(items:readonly string[])=>items.map(x=><option key={x} value={x}>{x}</option>);
const same=(a:StudyProgram,b?:StudyProgram)=>!!b && (Object.keys(a) as (keyof StudyProgram)[]).every(k=>JSON.stringify(a[k])===JSON.stringify(b[k]));

function Welcome({choose}:{choose:Props['example']}) {
  return <section className="data-welcome">
    <svg viewBox="0 0 300 140" aria-hidden="true">
      {Array.from({length:6},(_,r)=><g key={r}>{[36,48,38].map((w,j)=>
        <rect key={j} x={[14,55,108][j]} y={13+r*19} width={w} height="14" rx="3" fill={j===2?'#157359':'#2455dc'} opacity={r===0?.97:.12+((j*7+r*3)%8)*.04}/>)}</g>)}
      <path d="M159 68h25m-7-7 7 7-7 7" stroke="#667692" fill="none" strokeWidth="1.6"/>
      {Array.from({length:27},(_,i)=><circle key={i} cx={199+(i*19)%88} cy={105-((i*19)%88)*.85+14*Math.sin(i*7)} r="3.1" opacity=".8" fill={i%4?'#2455dc':'#157359'}/>)}
      <path d="M193 111l97-84" fill="none" stroke="#2455dc" strokeWidth="1.5"/>
    </svg>
    <h2>Start with your data</h2>
    <p>Drop a CSV here to group similar rows. For predictions, add training and test CSVs and an optional sample submission.</p>
    <div className="data-demos">
      <strong>Try a practice dataset</strong>
      {Object.entries({titanic:'Titanic', 'house-prices':'House Prices', 'customer-groups':'Clustering', spaceship:'Spaceship Titanic','digit-submission':'Digit Recognizer','photo-submission':'Image labels'}).map(([id,name])=>
        <button key={id} onClick={()=>choose(id)}>{name}<ArrowRight size={14}/></button>)}
    </div>
  </section>;
}

function DataGrid({table,shared,s,edit,canChoose}:{table:Table;shared:string[];s:StudyProgram;edit:(patch:Partial<StudyProgram>)=>void;canChoose:boolean}) {
  const [rows,showRows]=useState(false),[query,search]=useState(''),[page,move]=useState(0);
  const fields=useMemo(()=>profile(table),[table]);
  const active=fields.filter(c=>c.name.toLowerCase().includes(query.toLowerCase()));
  const count=rows?20:48, pages=Math.max(1,Math.ceil(active.length/count)),current=Math.min(pages-1,page);
  const visible=active.slice(current*count,(current+1)*count);
  const excluded=[s.target,s.id,...(['Group','Time series'].includes(s.split)?[s.key]:[])];
  const features=table.columns.filter(c=>!excluded.includes(c) && (!shared.length||shared.includes(c)));
  const selected=new Set(s.features==='*'?features:s.features.split(',').map(x=>x.trim()));
  const hasTarget=table.columns.includes(s.target);
  const correlations=useMemo(()=>new Map(visible.map(c=>[c.name,hasTarget && c.type==='Number' ? correlation(table,c.name,s.target) : null])),
    [table,s.target,current,query,rows]);
  return <>
    <div className="data-toolrow">
      <div className="data-subtabs">{['Columns','Rows'].map((name,i)=><button type="button" key={name} aria-pressed={rows===!!i} onClick={()=>{showRows(!!i);move(0);}}>{name}</button>)}</div>
      <label className="data-search"><Search size={15}/><input aria-label="Find columns" placeholder="Find column" value={query} onChange={e=>{search(e.target.value);move(0);}}/></label>
      {pages>1 && <div className="data-pages"><button aria-label="Previous columns" disabled={!current} onClick={()=>move(current-1)}><ChevronLeft size={15}/></button>{current+1}/{pages}
        <button aria-label="Next columns" disabled={current>=pages-1} onClick={()=>move(current+1)}><ChevronRight size={15}/></button></div>}
    </div>
    <div className="data-grid" tabIndex={0}>
    {!active.length?<p>No matching columns.</p>:rows?<table>
      <thead><tr>{visible.map(c=><th key={c.name}>{c.name}</th>)}</tr></thead>
      <tbody>{table.rows.slice(0,40).map((row,i)=><tr key={i}>{visible.map(c=>{
        const v=row[table.columns.indexOf(c.name)];return <td key={c.name} title={String(v??'')}>{v==null?<em>missing</em>:String(v)}</td>;
      })}</tr>)}</tbody>
    </table>:<table>
      <thead><tr><th>Column</th><th>Type</th><th>Unique</th><th>Missing</th><th>Mean</th>{hasTarget&&<th title="Pearson correlation with the target">Corr.</th>}<th>Min</th><th>Max</th></tr></thead>
      <tbody>{visible.map(c=>{
        const role=c.name===s.target?'Target':c.name===s.id?'ID':excluded.includes(c.name)?'Split':canChoose&&!features.includes(c.name)?'Train only':'';
        const r=correlations.get(c.name)??null;
        return <tr key={c.name}>
          <td><label>{!role && canChoose&&<input type="checkbox" checked={selected.has(c.name)} aria-label={'Feature '+c.name}
            onChange={e=>{if(e.target.checked) selected.add(c.name);else selected.delete(c.name);edit({features:features.filter(n=>selected.has(n)).join(',')});}}/>}
            <span title={c.name}>{c.name}</span>{role&&<b>{role}</b>}</label></td>
          <td>{c.type}</td><td>{c.distinct}</td><td className={c.missing?'data-missing':''}>{c.missing}</td><td>{short(c.mean)}</td>
          {hasTarget&&<td><span className="data-corr" style={{color:r===null?'':r<0?'var(--red)':'var(--accent)'}}>{short(r)}</span></td>}
          <td>{short(c.min)}</td><td>{short(c.max)}</td>
        </tr>;
      })}</tbody>
    </table>}
    </div>
    <div className="data-caption"><span>{rows?'First '+Math.min(40,table.rows.length)+' rows':'Profile of '+Math.min(501,table.rows.length)+' preview rows'} · {fields.length} columns</span>
      {canChoose&&!rows&&<button type="button" onClick={()=>edit({features:'*'})}>Use all shared features</button>}</div>
  </>;
}

function ExportOptions({s,notify}:{s:StudyProgram;notify:(msg:string)=>void}) {
  const [engine,choose]=useState<Engine>('Study models'),[gpu,useGPU]=useState(false);
  const save=(format:'py'|'ipynb')=>{
    try {
      const body=exportStudy(s,engine,gpu,format);
      const link=document.createElement('a');
      link.href=URL.createObjectURL(new Blob([body],{type:format==='py'?'text/x-python':'application/x-ipynb+json'}));
      link.download='eidovel-'+(s.target||'clusters').replace(/[^\w-]/g,'-')+'.'+format;
      link.click();window.setTimeout(()=>URL.revokeObjectURL(link.href),1000);
    } catch(e){notify((e as Error).message);}
  };
  return <details className="data-export">
    <summary><Braces size={16}/>Python &amp; Kaggle Notebook</summary>
    {s.model==='K-means'?<p>Export the clustering workflow with scikit-learn and attach the input CSVs.</p>:<>
    <p>Study models uses the same scikit-learn steps as Blocks. Attach the CSVs on Kaggle or place them beside the script. Choose another backend below to replace the first estimator.</p>
    <label>First model in Python<select aria-label="First model in Python" value={engine} onChange={e=>{choose(e.target.value as Engine);useGPU(false);}}>{options(engines)}</select></label>
    {['XGBoost','CatBoost'].includes(engine)&&<label className="data-check"><input type="checkbox" checked={gpu} onChange={e=>useGPU(e.target.checked)}/>Use NVIDIA GPU</label>}</>}
    <div className="data-actions"><button onClick={()=>save('ipynb')}><Download/>Notebook</button><button onClick={()=>save('py')}><Download/>Script</button></div>
  </details>;
}

export default forwardRef<DataHandle,Props>(function DataWorkbench({library,state,draft,setDraft,busy,apply,close,files,example,completed},ref) {
  const csv=library.files.filter(f=>f.kind==='csv');
  const current=useMemo(()=>readStudy(state),[state]);
  const manual=useMemo(()=>!current && hasCompetitionBlocks(state),[current,state]);
  const custom=manual && !draft;
  const [picked,pick]=useState('');
  const inspected=csv.find(f=>f.name===picked)??csv.find(f=>/train/i.test(f.name))??csv[0];
  const preview=useMemo(()=>custom?sampleFile(inspected):undefined,[custom,inspected]);
  const inferred=useMemo(()=>inferStudy(library.files),[library.files]);
  const s=draft ?? current ?? inferred;
  const cluster=s.model==='K-means',k=cluster?s.firstOptions?.size??3:3;
  const [role,selectRole]=useState<Role>('train');
  const [error,warn]=useState(''),[progress,notify]=useState('');
  const [drag,dragging]=useState(false);
  const picker=useRef<HTMLInputElement>(null), directory=useRef<HTMLInputElement|null>(null);
  const edit=(patch:Partial<StudyProgram>)=>{setDraft({...s,...patch});warn('');};
  const source=(role:Role)=>csv.find(f=>f.name===s[role]);
  const train=source('train'),test=source('test'),sample=source('sample');
  const a=useMemo(()=>sampleFile(train),[train]), b=useMemo(()=>sampleFile(test),[test]), c=useMemo(()=>sampleFile(sample),[sample]);
  const predictionTable=cluster&&!s.test?a.table:b.table;
  const rowID=(cols:string[])=>cols.find(x=>/^(id|filename)$/i.test(x)||/(?:[_ -]id|Id|ID)$/.test(x))??'';
  const setTask=(task:string)=>{
    const reg=task==='Regression';
    if(task==='Clustering'){
      // Do not turn a known answer column into a feature on a labeled data set.
      const id=a.table.columns.includes(s.id)?s.id:rowID(a.table.columns);
      const features=s.test && s.features==='*' && !s.target.includes(',')&&!a.table.columns.some(c=>c.includes(','))
        ?a.table.columns.filter(c=>c!==s.target&&c!==id&&b.table.columns.includes(c)).join(',')||'*':s.features;
      edit({model:'K-means',target:'',features,id,test:'',sample:'',second:'None',firstOptions:undefined,secondOptions:undefined,
        metric:'Accuracy',output:'Labels',key:'',split:'K-fold',result:'clusters.csv',predictionName:'cluster',logTarget:undefined});
      selectRole('train');
      return;
    }
    const base=cluster?inferStudy(csv,{train:s.train,test:s.test||inferred.test,sample:s.sample||inferred.sample}):s;
    setDraft({...base,metric:reg?'RMSE':'Accuracy',logTarget:false,split:reg?'K-fold':'Stratified',output:reg?'Values':'Labels',key:'',second:'None',
      model:reg&&base.model==='Linear SVM'?'Linear':base.model});
    warn('');
  };
  const changeRole=(key:Role,name:string)=>{
    const roles={train:s.train,test:s.test,sample:s.sample,[key]:name};
    const next=inferStudy(csv,roles);
    const columns=sampleFile(csv.find(f=>f.name===(roles.test||roles.train))).table.columns;
    if(cluster)edit({...roles,...key==='sample'?{}:{features:'*',id:columns.includes(s.id)?s.id:rowID(columns)}});
    else setDraft(key==='sample'?{...s,...roles}:next);
    if(name) selectRole(key);
    else selectRole('train');
    warn('');
  };
  const upload=async(inputs: File[], folder=false)=>{
    if (busy || progress || !inputs.length) return;
    notify('Reading files…');warn('');
    try {
      const loaded:StudioFile[]=[];
      if (folder) {
        for (const f of await pictureTables(inputs,notify)) loaded.push(library.put(f,'upload'));
      } else {
        for(const file of inputs) {
          if (!/\.csv$/i.test(file.name)) throw new Error('Choose CSV files. Extract archives before adding files.');
          loaded.push(await uploadFile(file,library.put));
        }
      }
      if(custom){pick(loaded[0]?.name??'');return;}
      const updated=[...loaded,...csv.filter(f=>!loaded.some(x=>x.name===f.name))];
      const incoming=inferStudy(loaded);
      const next=inferStudy(updated,{train:incoming.train || s.train,test:incoming.test || s.test,sample:incoming.sample || (folder||incoming.train&&incoming.test?'':s.sample)});
      if(cluster){
        const id=rowID(sampleFile(loaded.find(f=>f.name===next.train)).table.columns);
        edit({train:next.train,test:incoming.test||'',sample:incoming.sample||'',features:'*',id});
      }else setDraft(next);
      selectRole('train');
    }catch(e){warn((e as Error).message);}
    finally{notify('');}
  };
  const regression=!cluster && continuous(s.metric);
  const models=estimators.filter(x=>!regression||x!=='Linear SVM');
  const byKey=!cluster&&['Time series','Group'].includes(s.split);
  let issue=a.error||b.error||c.error||'', count=0;
  if (!issue) {
    if(cluster && (!train || s.test&&!test || s.sample&&!sample))issue='Choose a training CSV and check the optional files.';
    else if (!cluster && (!train || !test || s.sample && !sample)) issue='Choose training and test files, and add the selected template.';
    else if (new Set([s.train,s.test,s.sample].filter(Boolean)).size!==[s.train,s.test,s.sample].filter(Boolean).length) issue='Choose different files for each role.';
    else if (byKey && !s.key) issue='Choose a group or time column.';
    else if (!Number.isInteger(s.seed)||s.seed<0||s.seed>2147483647) issue='Use a whole seed from 0 to 2147483647.';
    else if (cluster && (!Number.isInteger(k)||k<2||k>512)) issue='Choose 2–512 clusters.';
    else if (cluster && a.table.rows.length<501 && k>a.table.rows.length)issue='Use at least one row per cluster.';
    else if (!cluster && (!Number.isInteger(s.folds)||s.folds<2||s.folds>20)) issue='Choose 2–20 folds.';
    else if (s.id && !predictionTable.columns.includes(s.id)) issue='Choose an ID in the table used for predictions.';
    else if (s.sample && s.id && !c.table.columns.includes(s.id)) issue='Choose a shared ID for test and template.';
    else if (!s.result.trim() || !/\.csv$/i.test(s.result) || /[\\/:*?"<>|]/.test(s.result) || s.result==='validation.csv') issue='Choose a valid CSV filename for predictions.';
    else if ([s.result,'validation.csv'].some(x=>csv.some(f=>f.name.toLowerCase()===x.toLowerCase() && !['result','snapshot'].includes(f.source)))) issue='An input uses a result filename. Rename it before running.';
    else try{count=featureNames(a.table,predictionTable,s).length;}catch(e){issue=(e as Error).message;}
  }
  const prepare=()=>{
    if (busy||progress) return false;
    if (issue){warn(issue);return false;}
    if (!same(s,current)){
      const blocks=state.blocks?.blocks??[];
      const replace=blocks.length>1 || blocks.length===1 && (blocks[0].type!=='eidovel_when_clicked' || !!blocks[0].next);
      if (replace && !current && !window.confirm('Replace the current blocks with this data program? Export your project first to keep a copy. You can undo this change in Studio.')) return false;
      try{apply(studyWorkspace(s));setDraft(undefined);}catch(e){warn((e as Error).message);return false;}
    }
    return true;
  };
  useImperativeHandle(ref,()=>({prepare:()=>custom?!busy&&!progress:prepare(),snapshot:()=>{
    if(!draft || same(s,current)) return;
    if(issue) throw new Error(issue);
    if(!current && state.blocks?.blocks?.[0]?.next) throw new Error('Build the data blocks first, or switch to Blocks to export the current program.');
    return studyWorkspace(s);
  }}));
  const output=completed && same(s,current) && same(s,completed.program) && !issue &&
    [s.train,s.test,s.sample,s.result].filter(Boolean).every(name=>{
      const file=library.find(name);
      return file && completed.files.has(file);
    }) && csv.find(f=>f.name===s.result && f.source==='result');
  const view=source(role)?role:'train';
  const table={train:a,test:b,sample:c}[view].table;
  const cols=a.table.columns;
  const roleOptions=csv.filter(f=>!['result','snapshot'].includes(f.source));
  return <section className={'data-workbench'+(drag?' data-drag':'')} aria-label="Data workspace"
    onDragOver={e=>{e.preventDefault();dragging(true);}} onDragLeave={e=>{if(!e.currentTarget.contains(e.relatedTarget as Node)) dragging(false);}}
    onDrop={e=>{e.preventDefault();dragging(false);void upload(Array.from(e.dataTransfer.files));}}>
    <input hidden aria-label="Import CSV files" ref={picker} type="file" multiple accept=".csv" onChange={e=>{void upload(Array.from(e.target.files??[]));e.target.value='';}}/>
    <input hidden aria-label="Import image dataset" ref={el=>{directory.current=el;el?.setAttribute('webkitdirectory','');}} type="file" multiple onChange={e=>{void upload(Array.from(e.target.files??[]),true);e.target.value='';}}/>
    <div className="data-scroll">
      <header className="data-heading">
        <h2>Data</h2>
        <div className="data-actions">
          <button onClick={files}><FolderOpen/>Files</button>
          <button disabled={busy||!!progress} onClick={()=>directory.current?.click()} title="Choose one folder with train/<class>/ and test/ images"><Image/>Image folder</button>
          <button className="data-primary" disabled={busy||!!progress} onClick={()=>picker.current?.click()}><Upload/>Add CSV</button>
        </div>
      </header>
      {(error||progress)&&<div className={'data-message'+(error?' is-error':'')} role="status">{error||progress}</div>}
      {!custom && !current && roleOptions.length>0 && state.blocks?.blocks?.[0]?.next &&
        <p className="data-hint">Data settings create a new training program. Switch to Blocks to run your existing logic.</p>}
      {custom ? <>
        <section className="data-setup">
          <h3>Custom competition program</h3>
          <p>Run uses your connected blocks. Edit the model in Blocks or download the program from Python.</p>
          {csv.length>0&&<label>Inspect CSV<select value={inspected?.name} onChange={e=>pick(e.target.value)}>{options(csv.map(f=>f.name))}</select></label>}
        </section>
        {preview?.table.columns.length ? <section className="data-sheet custom-sheet">
          <DataGrid key={inspected.name} table={preview.table} shared={[]} canChoose={false} s={{...s,id:'',target:'',key:''}} edit={edit}/>
        </section> : <p>{preview?.error || 'Add CSV files to inspect their columns here.'}</p>}
      </> : !roleOptions.length&&!current ? <Welcome choose={example}/> :
      <fieldset disabled={busy||!!progress} className="data-layout">
        <div className="data-main">
          <div className="data-sources">
          {roles.map(([key,title])=><label key={key}>{title}
            <select aria-label={title} value={s[key]} onChange={e=>changeRole(key,e.target.value)}>
              <option value="">{key==='sample'?'Optional':cluster&&key==='test'?'Use training rows':'Choose file'}</option>
              {s[key]&&!source(key)&&<option value={s[key]}>{s[key]} (missing)</option>}
              {options(roleOptions.map(f=>f.name))}
            </select>
          </label>)}
          </div>
          <section className="data-sheet">
            <div className="data-tabs">{roles.filter(([key])=>source(key)).map(([key,title])=>
              <button key={key} aria-pressed={key===view} onClick={()=>selectRole(key)}>{title.split(' ')[0]}</button>)}
              <span>{bytes(source(view)?.size??0)}</span>
            </div>
            {table.columns.length>0?<DataGrid key={view+source(view)?.name} table={table} shared={b.table.columns} canChoose={view==='train'} s={s} edit={edit}/>:<p>Add a CSV to inspect its columns.</p>}
          </section>
          <ExportOptions key={cluster?'cluster':'supervised'} s={s} notify={warn}/>
        </div>
        <aside className="data-setup">
          <h3>Learning task</h3>
          <label>Task<select aria-label="Task" value={cluster?'Clustering':regression?'Regression':'Classification'} onChange={e=>setTask(e.target.value)}>
            {options(taskTypes)}
          </select></label>
          <p>{cluster?'Group similar rows without a target column.':regression?'Predict a number, such as a price.':'Predict a category, such as yes or no.'}</p>
          <div className="data-fields">
            {!cluster&&<label>Target<select aria-label="Target" value={s.target} onChange={e=>edit({target:e.target.value,features:'*'})}>{options(cols)}</select></label>}
            <label>Row ID<select aria-label="Row ID" value={s.id} onChange={e=>edit({id:e.target.value,features:'*'})}><option value="">Row order</option>{options(predictionTable.columns)}</select></label>
            {cluster&&<label>Clusters<input aria-label="Clusters" type="number" min={2} max={512} value={k||''} onChange={e=>edit({
              firstOptions:{model:'K-means',size:Number(e.target.value),seed:s.seed,depth:0}
            })}/></label>}
          </div>
          {!cluster&&<label>Metric<select aria-label="Metric" value={s.metric} onChange={e=>edit({metric:e.target.value as StudyProgram['metric'],logTarget:e.target.value==='RMSLE'})}>{options(regression?continuousMetrics:classMetrics)}</select></label>}
          {regression&&<label>Target scale<select aria-label="Target scale" value={(s.logTarget??s.metric==='RMSLE')?'log':'original'} onChange={e=>edit({logTarget:e.target.value==='log'})}>
            <option value="original">Original</option><option value="log">log(1 + y)</option></select></label>}
          <h3>Training</h3>
          {cluster?<label>K-means seed<input aria-label="Seed" type="number" min="0" max="2147483647" value={s.seed} onChange={e=>edit({seed:Number(e.target.value)})}/></label>:<>
          <label>Model<select aria-label="Model" value={s.model} onChange={e=>edit({model:e.target.value as StudyProgram['model'],second:'None'})}>{options(models)}</select></label>
          <div className="data-fields">
            <label>Validation<select aria-label="Validation" value={s.split} onChange={e=>edit({split:e.target.value as StudyProgram['split'],key:''})}>{options(foldMethods.filter(x=>!regression||x!=='Stratified'))}</select></label>
            <label>Folds<input type="number" min={2} max={20} value={s.folds||''} onChange={e=>edit({folds:Number(e.target.value)})}/></label>
          </div>
          {byKey&&<label>{s.split==='Group'?'Group column':'Time column'}<select value={s.key} onChange={e=>edit({key:e.target.value,features:'*'})}><option value="">Choose column</option>{options(cols.filter(c=>c!==s.target))}</select></label>}
          <details>
            <summary>Blend models &amp; seed</summary>
            <label>Second model<select aria-label="Second model" value={s.second} onChange={e=>edit({second:e.target.value as StudyProgram['second']})}>{options(['None',...models.filter(m=>m!==s.model)])}</select></label>
            {s.second!=='None'&&<label>First model weight · {Math.round(s.weight*100)}%<input type="range" min="0" max="1" step=".05" value={s.weight} onChange={e=>edit({weight:Number(e.target.value)})}/></label>}
            <label>Seed<input type="number" min="0" max="2147483647" value={s.seed} onChange={e=>edit({seed:Number(e.target.value)})}/></label>
          </details></>}
          <h3>{cluster?'Cluster assignments':'Submission'}</h3>
          {cluster&&<p>Each {s.test?'test':'training'} row receives a cluster number starting at 0.</p>}
          {!cluster&&!regression&&<label>Predict<select aria-label="Predict" value={s.output} onChange={e=>edit({output:e.target.value as StudyProgram['output']})}>{options(['Labels','Probability','All classes'])}</select></label>}
          <label>Result file<input value={s.result} onChange={e=>edit({result:e.target.value.trim()})}/></label>
          {s.output==='Probability'&&<p>Probability of the second sorted class.</p>}
          {!s.id&&<p>Uses 1-based row numbers, or the template’s IDs in row order.</p>}
        </aside>
      </fieldset>}
      <p className="data-note">Files stay in this tab. Export the project to keep them. Image folders use train/class-name/ and test/ with 8 × 8 RGB features.</p>
    </div>
    {custom ? <footer className="data-footer">
      <span>{inspected && bytes(inspected.size)}</span>
      {inspected && <button onClick={()=>downloadFile(inspected)}><Download/>Download CSV</button>}
      <button disabled={busy||!!progress} onClick={()=>setDraft(inferred)}>New setup</button>
      <button className="data-primary" onClick={close}><Blocks/>Edit blocks</button>
    </footer> : !!(roleOptions.length||current||manual)&&<footer className="data-footer">
      <span className={issue?'is-issue':''}>{issue || (output?<><Check size={16}/>Checked · {s.result}</>:<><FileSpreadsheet size={16}/>{count} features · {cluster?k+' clusters':s.folds+' folds · '+s.metric}</>)}</span>
      {draft && (current||manual) && !same(s,current) && <button onClick={()=>{setDraft();warn('');}}>Reset</button>}
      {output&&<button className="data-primary" onClick={()=>downloadFile(output)}><Download/>Download CSV</button>}
      <button disabled={busy||!!issue||!!progress} onClick={()=>{if(prepare())close();}}><Blocks/>{same(s,current)?'View blocks':'Build blocks'}</button>
    </footer>}
  </section>;
});
