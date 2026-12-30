import { Images, ChevronRight } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { acceptsFile, canonicalFormat, extensions, formatNumber, isTable, previewCsv } from '@eidovel/core';
import { bytes, downloadFile, uploadFile, type FileLibrary, type PendingFile, type StudioFile } from './fileLibrary';
import ImagePicker, { ImageBrowser } from './ImagePicker';
import type { ImageRequest, Value } from '@eidovel/core';
import './files.css';

export interface ImagePrompt {
  request: ImageRequest;
  accept: (value: Value) => void;
  cancel: () => void;
}

export interface FilePanelProps {
  image?: ImagePrompt | null;
  library: FileLibrary;
  pending: PendingFile | null;
  addBlock: (file: StudioFile) => void;
}

function Preview({ file }: { file: StudioFile }) {
  return useMemo(() => {
    try {
      if (file.kind === 'csv') {
        const table = previewCsv(file.text, file.size > 1048576 ? 7 : Infinity);
        if (!isTable(table)) return null;
        return (
          <>
            <p className="file-note">{file.size > 1048576 && table.rows.length > 6 ? '7+' : table.rows.length} rows × {table.columns.length} columns · first {Math.min(6, table.rows.length)} rows</p>
            <div className="file-table" tabIndex={0}>
              <table>
                <thead><tr>{table.columns.slice(0, 40).map((col, i) => <th key={i} title={col}>{col}</th>)}</tr></thead>
                <tbody>{table.rows.slice(0, 6).map((row, i) => (
                  <tr key={i}>{row.slice(0, 40).map((cell, j) => (
                    <td key={j} title={String(cell ?? '')}>
                      {cell == null || (typeof cell === 'string' && !cell.trim()) ? <em>missing</em>
                        : typeof cell === 'number' ? formatNumber(cell) : String(cell)}
                    </td>
                  ))}</tr>
                ))}</tbody>
              </table>
            </div>
            {table.columns.length > 40 && <p className="file-note">Preview limited to the first 40 columns.</p>}
          </>
        );
      }
      if (file.kind === 'model' || file.kind === 'weights') {
        const contents = JSON.parse(file.text);
        if (canonicalFormat(contents?.format) !== 'eidovel.' + file.kind) throw new Error('Unexpected Eidovel file format.');
        const training = contents?.trainingState;
        if (file.kind === 'model' && training && Number.isInteger(training.epoch)) {
          const losses = training.history?.losses;
          const loss = losses?.[training.epoch - 1];
          return (
            <div className="file-model">
              <strong>Epoch {training.epoch} · {String(training.optimizer).toUpperCase()}</strong>
              <p>{Array.isArray(contents.layers) ? contents.layers.length : '?'} layers
                {Number.isFinite(loss) && ` · loss ${formatNumber(loss)}`}
                {Array.isArray(losses) && ` · ${losses.length} epochs recorded`}</p>
              <p>Use Load model and Resume to continue training, or Predict to use these weights.</p>
            </div>
          );
        }
        return (
          <p className="file-note">{file.kind === 'model' ? 'Architecture and trained weights. Load the model to predict without retraining.'
            : 'Weights only. Compile a matching network before loading.'}</p>
        );
      }
      let text = file.text;
      if (file.kind === 'json' && text.length <= 64000) text = JSON.stringify(JSON.parse(text), null, 2);
      return <pre className="file-sample">{text.slice(0, 1600)}{text.length > 1600 && '…'}</pre>;
    } catch (e) {
      return <p className="file-error" role="alert">{(e as Error).message}</p>;
    }
  }, [file]);
}

function FileRow({ file, library, pending, addBlock }: FilePanelProps & { file: StudioFile }) {
  const [expanded, setExpanded] = useState(false);
  const [confirm, setConfirm] = useState(false);
  const matching = pending && acceptsFile(pending, file.name);
  return (
    <li className="file-item">
      <div className="file-heading">
        <button type="button" className="file-summary" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
          <span className="file-caret" aria-hidden>{expanded ? '▾' : '▸'}</span>
          <span><strong>{file.name}</strong><small>{file.kind.toUpperCase()} · {bytes(file.size)}</small></span>
        </button>
        {matching && <button type="button" className="run-btn" onClick={() => pending.choose(file)}>Use file</button>}
      </div>
      {expanded && <Preview file={file} />}
      <div className="file-actions">
        {confirm ? (
          <>
            <span>Remove from this tab?</span>
            <button type="button" className="link-btn" onClick={() => setConfirm(false)}>Cancel</button>
            <button type="button" className="link-btn file-remove" onClick={() => library.remove(file.name)}>Remove</button>
          </>
        ) : (
          <>
            <button type="button" className="link-btn" onClick={() => downloadFile(file)}>Download</button>
            {!pending && <button type="button" className="link-btn" onClick={() => addBlock(file)}>+ Read block</button>}
            <button type="button" className="link-btn file-remove" onClick={() => setConfirm(true)}>Remove</button>
          </>
        )}
      </div>
    </li>
  );
}

export default function FilesPanel(props: FilePanelProps) {
  const { library, pending } = props;
  const [images, browse] = useState(false);
  const picker = useRef<HTMLInputElement>(null);
  const [error, setError] = useState('');
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const { setUnseen, files } = library;
  useEffect(() => { setUnseen(false); }, [setUnseen, files]);
  useEffect(() => { setError(''); }, [pending]);
  const receive = async (list: File[]) => {
    if (busy || !list.length) return;
    setError('');
    setBusy(true);
    try {
      for (const file of list) {
        if (pending && !acceptsFile(pending, file.name)) throw new Error('Choose a matching file for this block.');
        const added = await uploadFile(file, library.put);
        if (pending) {
          pending.choose(added);
          break;
        }
      }
    } catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  };
  if (props.image) {
    return <ImagePicker key={props.image.request.blockId} {...props.image} />;
  }
  if (images && !pending) return <ImageBrowser back={()=>browse(false)}/>;
  const expected = pending?.kind === 'auto' ? 'CSV, JSON or TXT' : pending ? extensions[pending.kind] : '';
  const groups = [
    { title: 'Results', items: files.filter(file => file.source === 'result') },
    { title: 'Data & models', items: files.filter(file => file.source === 'upload' || file.source === 'example') },
    { title: 'Snapshots', items: files.filter(file => file.source === 'snapshot') },
  ];
  return (
    <div className="files-panel" onDragOver={e => { e.preventDefault(); setDragging(true); }}
      onDragLeave={e => { if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragging(false); }}
      onDrop={e => { e.preventDefault(); setDragging(false); void receive(Array.from(e.dataTransfer.files)); }}>
      {pending && (
        <div className="file-request" role="status">
          <strong>Waiting for {pending.name || expected}</strong>
          <p>Choose a file below or add one to continue. Stop cancels this request.</p>
        </div>
      )}
      <input type="file" ref={picker} hidden multiple={!pending}
        aria-label="Add local files"
        accept={pending && pending.kind !== 'auto' ? (['weights', 'model'].includes(pending.kind) ? '.json' : extensions[pending.kind]) : '.csv,.json,.txt'}
        onChange={event => {
          void receive(Array.from(event.target.files ?? []));
          event.target.value = '';
        }} />
      <button type="button" className={'file-drop' + (dragging ? ' is-dragging' : '')} disabled={busy}
        onClick={() => picker.current?.click()}>
        <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor"
          strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
          <path d="M12 16V4m-5 5 5-5 5 5M4 15v4a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-4" />
        </svg>
        <strong>{busy ? 'Reading…' : pending ? 'Choose file' : 'Add files'}</strong>
        <span>{pending ? expected : 'Drop CSV, JSON, TXT, models or weights here'}</span>
      </button>
      {!pending && <button className="tool-btn loader-open" type="button" disabled={busy} onClick={()=>browse(true)}><Images size={18}/>Image datasets<ChevronRight size={17}/></button>}
      {error && <p className="file-error" role="alert">{error}</p>}
      {groups.map(({ title, items }) => items.length > 0 && (
        <section key={title}>
          <h3>{title}<span>{items.length}</span></h3>
          <ul>{items.map(file => <FileRow key={file.name} file={file} {...props} />)}</ul>
        </section>
      ))}
      <p className="file-note">Files stay in this tab until you reload or close it. Export includes every file here. Remove private data before sharing.</p>
      {files.some(f => f.source === 'snapshot') && <p className="file-note">Runs save trained models, dictionaries and tables as snapshots. New snapshots with the same name replace older ones.</p>}
      {!files.length && <p className="file-note">Use blocks from <strong>Programming → Files</strong> to read data, export results or save a trained model.</p>}
    </div>
  );
}
