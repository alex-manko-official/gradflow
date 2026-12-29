import * as Blockly from 'blockly';
import { inputNode, readNetworks, type NetworkPlan, type WorkspaceState } from '@gradflow/core';

export interface ModuleBranchRequest {
  state: WorkspaceState;
  plan: NetworkPlan;
  selected: string;
  branch: string[];
}

/** Follow exclusive upstream edges. Stop before taking a layer used by another branch. */
export function moduleBranch(state: WorkspaceState, blockId: string): ModuleBranchRequest | undefined {
  for (const plan of readNetworks(state)) {
    if (plan.locked) continue;
    const start = plan.nodes.find(n => !inputNode(n) && (n.id === blockId || n.op.id === blockId || n.source === blockId));
    if (!start) continue;
    const nodes = new Map(plan.nodes.map(n => [n.id, n]));
    const users = new Map<string, number>();
    for (const n of plan.nodes) {
      for (const id of new Set(n.parents)) users.set(id, (users.get(id) ?? 0) + 1);
    }
    const selected = new Set([start.id]);
    const queue = [...start.parents];
    while (queue.length) {
      const id = queue.pop()!;
      const parent = nodes.get(id);
      if (!parent || inputNode(parent) || selected.has(id) || users.get(id) !== 1 || plan.outputs.includes(id)) continue;
      selected.add(id);
      queue.push(...parent.parents);
    }
    return { state, plan, selected: start.id, branch: [...selected] };
  }
}

/** Resolve a fresh snapshot at click time, including unpersisted edits. */
export function branchMenu(ws: Blockly.WorkspaceSvg, select: (request: ModuleBranchRequest) => void) {
  const registry = Blockly.ContextMenuRegistry.registry;
  const id = 'gf_extract_module_' + ws.id;
  const request = (block?: Blockly.Block) => {
    if (!block || block.workspace !== ws || block.isShadow()) return;
    const value = ['gradflow_set', 'variables_set'].includes(block.type) ? block.getInputTargetBlock('VALUE') : block;
    if (!value?.outputConnection?.getCheck()?.some(t => t === 'Node' || t === 'Layer')) return;
    return moduleBranch(Blockly.serialization.workspaces.save(ws) as WorkspaceState, value.id);
  };
  registry.register({
    scopeType: Blockly.ContextMenuRegistry.ScopeType.BLOCK, id, weight: 2,
    displayText: 'Create module from branch…',
    preconditionFn: ({ block }) => request(block) ? 'enabled' : 'hidden',
    callback: ({ block }) => {
      const source = request(block);
      if (source) select(source);
    },
  });
  return () => registry.unregister(id);
}
