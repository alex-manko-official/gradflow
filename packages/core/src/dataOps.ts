import { EidovelError, isPrediction, isTensor, type Table, type TableCell, type Value } from './ir';
import type { AstBlock } from './interpreter';
import { asTable, checkSize, columnNames } from './tableData';
import { toNested } from './tensor';
import { blank, bestClass, scoreRows, validationFolds, type FoldMethod, type ScoreName } from './validation';
import { blend, column, submission, type OutputMode } from './submission';

export function profile(table: Table) {
  return table.columns.map((name,j) => {
    const unique = new Set<string>();
    let missing=0, count=0, sum=0, min=Infinity, max=-Infinity, numbers=true;
    for (const row of table.rows) {
      const v = row[j];
      if (blank(v)) {missing++; continue;}
      unique.add(String(v));
      if (!Number.isFinite(Number(v))) numbers=false;
      else {
        count++; sum+=Number(v);
        min=Math.min(min, Number(v)); max=Math.max(max, Number(v));
      }
    }
    const numeric = numbers && !!count;
    return { name, type: numeric ? 'Number' : unique.size ? 'Text' : 'Empty', missing, distinct:unique.size,
      min:numeric ? min : null, mean:numeric ? sum/count : null, max:numeric ? max : null };
  });
}
export function correlation(t:Table, a:string, b:string) {
  const x = column(t,a), y = column(t,b);
  let mx=0,my=0,xx=0,yy=0,xy=0,n=0;
  for (const row of t.rows) {
    if (blank(row[x]) || blank(row[y])) continue;
    const u = Number(row[x]), v = Number(row[y]);
    if (!Number.isFinite(u) || !Number.isFinite(v)) return null;
    const dx=u-mx, dy=v-my;
    n++; mx+=dx/n; my+=dy/n; xx+=dx*(u-mx); yy+=dy*(v-my); xy+=dx*(v-my);
  }
  return xx && yy ? xy/Math.sqrt(xx*yy) : null;
}

function table(columns:string[], rows: TableCell[][]): Table {
  checkSize(rows.length,columns.length);
  return {kind:'table',columns:columnNames(columns),rows};
}
function number(v: TableCell): number {
  if (blank(v) || !Number.isFinite(Number(v))) throw new EidovelError('Expected finite numbers. Fill missing values first.');
  return Number(v);
}
export const dataTypes = ['prediction_rows','fold_rows','join','group','filter','deduplicate','compute','date_part','clip','encode','profile','correlation','blend','submission','score'];
export function isDataOp(type:string) {return type.startsWith('eidovel_') && dataTypes.includes(type.slice(8));}

export function evalDataOp(b:AstBlock,input:(name:string, fallback?:Value)=>Value): Value {
  const f = (name:string, fallback='') => String(b.fields?.[name] ?? fallback).trim();
  const op=f('OP'), a=f('COLUMN'), other=f('B');
  if (b.type === 'eidovel_prediction_rows') {
    const value=input('PREDICTIONS'), source=input('SOURCE',null);
    const mode=f('MODE','Labels') as OutputMode;
    const raw = isPrediction(value) ? value.probs : isTensor(value) ? toNested(value,b.id) : value;
    const data = (Array.isArray(raw) ? raw : [raw]).map(x=>Array.isArray(x)?x:[x]);
    const width=data[0]?.length;
    if (!width || data.some(r=>r.length!==width || !r.every(Number.isFinite))) throw new EidovelError('Use finite prediction rows.');
    if (mode!=='All classes' && width!==1 && !isPrediction(value)) throw new EidovelError('Choose a single regression head or use All classes for probability rows.');
    if (mode==='Values' && width!==1) throw new EidovelError('Values requires one number per row.');
    if (mode==='Probability' && width>2) throw new EidovelError('Choose All classes for multiclass predictions.');
    const labels = isPrediction(value) && value.classNames?.length===width ? value.classNames : data[0].map((_,i)=>String(i));
    const t = source===null ? undefined : asTable(source);
    if (t && t.rows.length!==data.length) throw new EidovelError('Use one prediction per test row.');
    const key=t ? column(t,a) : -1;
    const rows=data.map((r,i)=>{
      const values = mode==='All classes' ? r : mode==='Labels' && isPrediction(value)
        ? [labels[bestClass(r)]] : [r[width-1]];
      return [t ? t.rows[i][key] : i+1,...values];
    });
    const output=table([a,...mode==='All classes' ? labels : [f('AS')]],rows);
    return submission(output,undefined,a,mode);
  }
  if (b.type === 'eidovel_score') {
    const truth = asTable(input('TABLE')), predictions = asTable(input('OTHER'));
    const i=column(truth,a);
    const cols = (other==='*' ? predictions.columns : columnNames(other)).map(c=>column(predictions,c));
    const metric = f('METRIC') as ScoreName;
    return scoreRows(metric,truth.rows.map(row=>number(row[i])),predictions.rows.map(row=>cols.map(j=>number(row[j]))));
  }
  const t = asTable(input('TABLE'),b.id);
  if (b.type === 'eidovel_fold_rows') {
    const method=f('SPLIT') as FoldMethod;
    const map=new Map<string,number>();
    const target=method==='Stratified' ? column(t,f('TARGET')) : -1;
    const labels=t.rows.map(row=>{
      if (target<0) return 0;
      if (blank(row[target])) throw new EidovelError('Stratification needs complete targets.');
      const name=String(row[target]);
      if (!map.has(name)) map.set(name,map.size);
      return map.get(name)!;
    });
    const key=['Group','Time series'].includes(method) ? column(t,f('KEY')) : -1;
    const folds=validationFolds(labels,method,Number(f('FOLDS')),Number(f('SEED')),key<0?undefined:t.rows.map(r=>r[key]));
    const index=Number(input('INDEX',1));
    if (!Number.isInteger(index) || index<1 || index>folds.length) throw new EidovelError('Choose a fold between 1 and '+folds.length+'.');
    const indices=folds[index-1][f('PART')==='validation'?'valid':'train'];
    return {kind:'table',columns:t.columns.slice(),rows:indices.map(i=>t.rows[i])};
  }
  if (b.type === 'eidovel_submission') {
    const sample = input('OTHER',null);
    return submission(t,sample === null ? undefined : asTable(sample),a,f('MODE') as OutputMode);
  }
  if (b.type === 'eidovel_blend') return blend(t,asTable(input('OTHER')),a,Number(f('WEIGHT')));
  if (b.type === 'eidovel_profile') return table(['column','type','missing','distinct','min','mean','max'],profile(t).map(c=>Object.values(c)));
  if (b.type === 'eidovel_correlation') return correlation(t,a,other);
  if (b.type === 'eidovel_deduplicate') {
    const keys = (a === '*' ? t.columns : columnNames(a)).map(name=>column(t,name));
    const seen = new Set<string>();
    return table(t.columns,t.rows.filter(row=>{
      const key = JSON.stringify(keys.map(i=>row[i]));
      if (seen.has(key)) return false;
      seen.add(key); return true;
    }));
  }
  const i=column(t,a);
  const append = (calc:(r:TableCell[])=>TableCell) => {
    checkSize(t.rows.length,t.columns.length+1);
    return table([...t.columns,f('AS')],t.rows.map(row=>[...row,calc(row)]));
  };
  if (b.type === 'eidovel_join') {
    const right = asTable(input('OTHER')), j=column(right,other || a);
    const keep = right.columns.map((_,k)=>k).filter(k=>k!==j);
    const names = [...t.columns,...keep.map(k=>t.columns.includes(right.columns[k]) ? right.columns[k]+'_right' : right.columns[k])];
    const lookup=new Map<string,TableCell[][]>();
    for (const r of right.rows) {
      if (blank(r[j])) continue;
      const key=String(r[j]);
      if (!lookup.has(key)) lookup.set(key,[]);
      lookup.get(key)!.push(r);
    }
    const rows:TableCell[][]=[];
    for (const r of t.rows) {
      const matches=blank(r[i]) ? undefined : lookup.get(String(r[i]));
      const add=matches ?? (op==='left' ? [[]] : []);
      checkSize(rows.length+add.length,names.length);
      for (const s of add) rows.push([...r,...keep.map(k=>s[k] ?? null)]);
    }
    return table(names,rows);
  }
  if (b.type === 'eidovel_group') {
    const j=op==='count' ? i : column(t,other);
    const groups = new Map<TableCell,{sum:number;min:number;max:number;n:number}>();
    for (const r of t.rows) {
      const g = groups.get(r[i]) ?? {sum:0,min:Infinity,max:-Infinity,n:0};
      groups.set(r[i],g);
      if (op!=='count' && blank(r[j])) continue;
      const x=op==='count' ? 1 : number(r[j]);
      g.sum+=x;g.min=Math.min(x,g.min);g.max=Math.max(x,g.max);g.n++;
    }
    return table([a,f('AS')],[...groups].map(([key,g])=>[key,!g.n ? null : op==='mean' ? g.sum/g.n : op==='min' ? g.min : op==='max' ? g.max : g.sum]));
  }
  if (b.type === 'eidovel_filter') {
    const value=f('VALUE');
    return table(t.columns,t.rows.filter(r=>{
      const v=r[i];
      if (op==='missing') return blank(v);
      if (op==='present') return !blank(v);
      if (blank(v)) return false;
      if (op==='=' || op==='≠') return (String(v)===value)===(op==='=');
      if (op==='contains') return String(v).includes(value);
      return op==='>' ? number(v)>number(value) : op==='<' ? number(v)<number(value) :
        op==='≥' ? number(v)>=number(value) : number(v)<=number(value);
    }));
  }
  if (b.type === 'eidovel_compute') {
    const j = t.columns.indexOf(other);
    return append(r=>{
      if (blank(r[i]) || j>=0 && blank(r[j])) return null;
      const x=number(r[i]),y=number(j<0 ? other : r[j]);
      return op==='+' ? x+y : op==='−' ? x-y : op==='×' ? x*y : !y ? null : x/y;
    });
  }
  if (b.type === 'eidovel_date_part') return append(r=>{
    if (blank(r[i])) return null;
    const d=new Date(String(r[i]));
    if (!Number.isFinite(d.getTime())) throw new EidovelError('Use ISO dates, such as 2026-03-20.');
    return op==='year' ? d.getUTCFullYear() : op==='month' ? d.getUTCMonth()+1 : op==='day' ? d.getUTCDate() : d.getUTCDay();
  });
  if (b.type === 'eidovel_clip') {
    const min=number(f('MIN')),max=number(f('MAX'));
    if (min>max) throw new EidovelError('Minimum exceeds maximum.');
    checkSize(t.rows.length,t.columns.length);
    return table(t.columns,t.rows.map(r=>r.map((v,j)=>j!==i || blank(v) ? v : Math.max(min,Math.min(max,number(v))))));
  }
  if (b.type === 'eidovel_encode') {
    const ref=asTable(input('REFERENCE',t)), j=column(ref,a);
    const target=op==='target mean' ? column(ref,other) : -1;
    const stats=new Map<TableCell,{n:number;sum:number;code:number}>();
    let total=0;
    for (const r of ref.rows) {
      const g=stats.get(r[j]) ?? {n:0,sum:0,code:stats.size};
      stats.set(r[j],g);
      const v=target<0 ? 0 : number(r[target]);
      g.n++;g.sum+=v;total+=v;
    }
    if (!ref.rows.length || target>=0 && ref===t && ref.rows.length<2) throw new EidovelError('Add more training rows to fit the encoder.');
    return append(r=>{
      const g=stats.get(r[i]);
      if (target<0) return g?.code ?? -1;
      const same=ref===t, own=same ? number(r[target]) : 0;
      if (g && g.n>+same) return (g.sum-own)/(g.n-+same);
      return (total-own)/(ref.rows.length-+same);
    });
  }
  throw new EidovelError('Unknown table operation.',{blockId:b.id});
}
