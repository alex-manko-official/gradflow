import { useEffect, useMemo, useRef, useState } from 'react';
import { extractModule, inputNode, nodeName, selectionPorts, type NetworkNode, type WorkspaceState } from '@gradflow/core';
import type { ModuleBranchRequest } from './moduleBranch';
import './moduleLibrary.css';

interface Props {
  request: ModuleBranchRequest;
  onClose: () => void;
  onApply: (next: WorkspaceState, definitionId: string) => void;
}
const label = (n: NetworkNode) => n?.caption || (n ? nodeName(n) : 'Missing connection');

export default function ModuleBranchDialog({ request, onClose, onApply }: Props) {
  const { state, plan, selected, branch } = request;
  const [name, rename] = useState(() => {
    let n = 1, proposed = 'Feature branch';
    while (plan.modules?.has(proposed)) proposed = 'Feature branch ' + ++n;
    return proposed;
  });
  const [ids, select] = useState(branch);
  const [error, warn] = useState('');
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => { ref.current?.showModal(); }, []);
  const ports = useMemo(() => selectionPorts(plan, ids), [plan, ids]);
  const layers = ports.report.order.filter(n => !inputNode(n));
  const choose = (next: string[]) => { select(next); warn(''); };
  const submit = () => {
    try {
      const next = extractModule(state, plan, ids, name);
      const def = next.blocks!.blocks!.find(b => b.type === 'gradflow_module_define' && b.fields?.NAME === name.trim())!;
      onApply(next, def.id);
    } catch (e) { warn((e as Error).message); }
  };
  return <dialog ref={ref} className="module-library ml-extract" aria-labelledby="ml-extract-title"
    onCancel={onClose} onKeyDown={e => e.stopPropagation()}>
    <header><h2 id="ml-extract-title">Create module from branch</h2></header>
    <form onSubmit={e => { e.preventDefault(); submit(); }}>
      <label>Module name
        <input required maxLength={80} value={name} onChange={e => { rename(e.target.value); warn(''); }} />
      </label>
      <p>Replace selected layers in {plan.name} with a reusable module. Connections to other layers become input and output ports.</p>
      <div className="ml-actions">
        <button type="button" onClick={() => choose([selected])}>This layer</button>
        <button type="button" onClick={() => choose(branch)}>Upstream branch</button>
        <button type="button" onClick={() => choose(layers.map(n => n.id))}>All layers</button>
      </div>
      <div className="ml-layer-list" role="group" aria-label="Layers in module">
        {layers.map((n, i) => <label key={n.id}>
          <input type="checkbox" checked={ids.includes(n.id)}
            onChange={e => choose(e.target.checked ? [...ids, n.id] : ids.filter(id => id !== n.id))} />
          <span>{i + 1} · {n.caption ? n.caption + ' · ' : ''}{nodeName(n)}</span>
          <code>{ports.report.details.get(n.id)?.shape?.join(' × ')}</code>
        </label>)}
      </div>
      <div className="ml-ports">
        <p>Inputs · {ports.inputs.map(label).join(', ') || '—'}</p>
        <p>Outputs · {ports.outputs.map(label).join(', ') || '—'}</p>
      </div>
      {error && <p role="alert">{error}</p>}
      <div className="ml-actions">
        <button type="button" onClick={onClose}>Cancel</button>
        <button className="ml-primary" disabled={!ids.length || !ports.inputs.length || !ports.outputs.length}>Create module</button>
      </div>
    </form>
  </dialog>;
}
