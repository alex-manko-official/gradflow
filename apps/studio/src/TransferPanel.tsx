import { useEffect, useRef, useState } from 'react';
import { disposeModel, inspectTransfer, MODEL_FILE_MAX_BYTES, previewFrame, restoreModel, serializeModel, transferWeights,
  type Model, type ModelWeight, type ProgramFile, type TransferReport } from '@gradflow/core';
import './transfers.css';

type Source = Pick<ProgramFile, 'name' | 'text'>;
interface Props {
  model: Model;
  title: string;
  weights: ModelWeight[];
  frozen: Model['frozen'];
  files: Source[];
  save: (text: string) => Promise<void>;
  close: () => void;
}

/** Never install proposed parameters on the live timeline. A new copy enters
 * Files only when the user confirms the displayed comparison. */
async function compare(props: Props, source: Source, overlap: boolean, apply: boolean) {
  const from = await restoreModel(source.text);
  let to: Model | undefined;
  try {
    to = previewFrame({ ...props.model, frozen: props.frozen }, props.weights);
    if (!apply) return inspectTransfer(from, to, overlap);
    transferWeights(from, to, overlap);
    await props.save(await serializeModel(to));
  } finally {
    disposeModel(from);
    if (to) disposeModel(to);
  }
}

export default function TransferPanel(props: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const picker = useRef<HTMLInputElement>(null);
  const [source, select] = useState<Source>();
  const [overlap, allow] = useState(false);
  const [error, warn] = useState('');
  const [saving, wait] = useState(false);
  const [report, show] = useState<TransferReport>();
  useEffect(() => {
    const node = dialog.current!;
    node.showModal();
    return () => node.close();
  }, []);
  useEffect(() => {
    let stale = false;
    show(undefined);
    warn('');
    if (source) {
      compare(props, source, overlap, false)
        .then(result => { if (!stale) show(result); })
        .catch(e => { if (!stale) warn((e as Error).message); });
    }
    return () => { stale = true; };
  }, [source, overlap, props.weights, props.frozen, props.model]);
  const upload = async (file: File) => {
    try {
      if (file.size > MODEL_FILE_MAX_BYTES) throw new Error('Choose a Gradflow model up to 32 MiB.');
      select({ name: file.name, text: await file.text() });
    } catch (e) { warn((e as Error).message); }
  };
  const submit = async () => {
    if (!source || !report?.copied || saving) return;
    wait(true);
    try { await compare(props, source, overlap, true); }
    catch (e) { warn((e as Error).message); wait(false); }
  };
  const selected = source ? props.files.indexOf(source) : -1;
  return <dialog ref={dialog} className="lab-transfer" aria-labelledby="transfer-title"
    onCancel={event => { event.preventDefault(); if (!saving) props.close(); }}>
    <h2 id="transfer-title">Transfer weights</h2>
    <p>Into <strong>{props.title}</strong></p>
    <div className="transfer-picker">
      <select aria-label="Source model" value={selected} disabled={saving}
        onChange={event => select(props.files[Number(event.target.value)])}>
        <option value={-1} disabled>{selected === -1 && source ? source.name : 'Select a model from Files…'}</option>
        {props.files.map((file, i) => <option key={file.name} value={i}>{file.name}</option>)}
      </select>
      <input type="file" accept=".json" hidden ref={picker} aria-label="Upload transfer source" onChange={event => {
        const file = event.target.files?.[0];
        event.target.value = '';
        if (file) void upload(file);
      }}/>
      <button disabled={saving} onClick={() => picker.current?.click()}>Browse…</button>
    </div>
    <label><input type="checkbox" checked={overlap} disabled={saving} onChange={e => allow(e.target.checked)}/>
      Copy overlapping coordinates when sizes differ</label>
    {props.model.layers.some(l=>l.type==='learned_position_2d')&&
      <p>Overlap resizes learned 2D positions by bilinear interpolation. Prefix tokens stay separate.</p>}
    {error && <p className="lab-error" role="alert">{error}</p>}
    {report ? <>
      <strong role="status">{report.copied.toLocaleString()} of {report.total.toLocaleString()} values can be copied</strong>
      <div className="transfer-list">
        <table>
          <thead><tr><th>Target</th><th>Source</th><th>Match</th><th>Values</th></tr></thead>
          <tbody>{report.slots.map((slot, i) => <tr key={i}>
            <td>{slot.layer + 1} · {slot.name} [{slot.shape.join(' × ')}]</td>
            <td>{slot.sourceLayer === undefined ? '—' : (slot.sourceLayer + 1) + ' · [' + slot.sourceShape?.join(' × ') + ']'}</td>
            <td>{slot.grid ? 'Resize 2D' : slot.match === 'block' ? 'Block' : slot.match === 'position' ? 'Position' : '—'}</td>
            <td>{slot.copied ? slot.copied.toLocaleString() : 'Keep'}</td>
          </tr>)}</tbody>
        </table>
      </div>
    </> : !error && <p>{source ? 'Comparing parameters…' :
      'Choose a .gradflow.model.json file to compare layers by block identity or position, parameter name and shape.'}</p>}
    <p>Frozen and unmatched values stay unchanged. Load the new model and use Resume to train with a fresh optimizer and history.</p>
    <div className="lab-buttons">
      <button disabled={saving} onClick={props.close}>Cancel</button>
      <button className="lab-commit" disabled={saving || !report?.copied || !!error} onClick={submit}>
        {saving ? 'Saving…' : 'Transfer & save copy'}
      </button>
    </div>
  </dialog>;
}
