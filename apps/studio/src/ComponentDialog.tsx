import { useEffect, useRef, useState } from 'react';
import type * as Blockly from 'blockly';
import { nextComponentName, saveComponent } from './componentBlocks';
import './componentDialog.css';

export default function ComponentDialog({ source, close }: { source: Blockly.BlockSvg; close: () => void }) {
  const count = Number(source.getFieldValue('COUNT'));
  const layers = Array.from({ length: count }, (_, i) => source.getInputTargetBlock('LAYER' + i));
  const [name, setName] = useState(() => nextComponentName(source.workspace));
  const [from, setFrom] = useState(1);
  const [through, setThrough] = useState(count);
  const [dynamic, setDynamic] = useState(true);
  const [replace, setReplace] = useState(true);
  const [error, setError] = useState('');
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => { ref.current?.showModal(); }, []);
  const selected = layers.slice(from - 1, through);
  const dense = selected.find(l => l?.type === 'gradflow_linear' && l.getInputTargetBlock('UNITS')?.type === 'math_number');
  const units = Number(dense?.getInputTargetBlock('UNITS')?.getFieldValue('NUM'));
  const parameter = Number.isSafeInteger(units) && units > 0 && units <= 4096 ? units : null;
  const options = layers.map((layer, i) => (
    <option key={i} value={i + 1}>{i + 1}. {layer?.toString(32) || 'Empty'}</option>
  ));

  return (
    <dialog ref={ref} className="component-dialog" onCancel={close} onKeyDown={e => e.stopPropagation()}
      aria-labelledby="component-title">
      <form onSubmit={e => {
        e.preventDefault();
        try {
          const def = saveComponent(source, name, from, through, dynamic ? parameter : null, replace) as Blockly.BlockSvg;
          close();
          def.select();
          def.workspace.centerOnBlock(def.id, true);
          def.workspace.getToolbox()?.refreshSelection();
        } catch (e) { setError((e as Error).message); }
      }}>
        <h2 id="component-title">Save layers as component</h2>
        <p>Reuse this group in Sequential or Apply. Each copy can have its own weights or share them.</p>
        <label>Name<input required value={name} maxLength={70} onChange={e => setName(e.target.value)} /></label>
        <label>From layer
          <select value={from} onChange={e => {
            const n = Number(e.target.value); setFrom(n); setThrough(Math.max(through, n));
          }}>{options}</select>
        </label>
        <label>Through layer
          <select value={through} onChange={e => {
            const n = Number(e.target.value); setThrough(n); setFrom(Math.min(from, n));
          }}>{options}</select>
        </label>
        {parameter && <label className="component-choice">
          <input type="checkbox" checked={dynamic} onChange={e => setDynamic(e.target.checked)} />
          Use component width for Dense layers with {parameter} units
        </label>}
        <label className="component-choice">
          <input type="checkbox" checked={replace} onChange={e => setReplace(e.target.checked)} />
          Replace the selected layers with this component
        </label>
        {error && <div role="alert">{error}</div>}
        <footer>
          <button type="button" className="link-btn" onClick={close}>Cancel</button>
          <button type="submit" className="run-btn">Save component</button>
        </footer>
      </form>
    </dialog>
  );
}
