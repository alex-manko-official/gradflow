import { canonicalFormat, upgradeBlockTypes } from './compatibility';
import type { AstBlock, WorkspaceState } from './interpreter';
import { componentDefinitions } from './components';
import { moduleDefinitions } from './modules';
import { EidovelError } from './ir';
import { MODEL_FILE_MAX_BYTES } from './modelFile';

interface ModuleFile {
  format: 'eidovel.module';
  version: 1;
  name: string;
  state: WorkspaceState;
  /** An optional full model snapshot. It is restored through the usual model loader. */
  modelText?: string;
}

const uses = ['eidovel_module_call', 'eidovel_module_repeat', 'eidovel_module_scan'];
const definition = 'eidovel_module_define';
const component = 'eidovel_component_define';
const componentUse = 'eidovel_component';
const nameOf = (b: AstBlock) => String(b.fields?.NAME ?? '').trim();
const maxBlocks = 5000;
const maxBytes = 4 * 1024 * 1024;

function check(valid: unknown, message: string): asserts valid {
  if (!valid) throw new EidovelError(message);
}

/** Walk both real blocks and obscured shadows so restoring a shadow cannot revive a stale reference. */
function walk(root: AstBlock[], visit: (b: AstBlock) => void) {
  let count = 0;
  function traverse(b: AstBlock, depth: number) {
    check(++count <= maxBlocks && depth <= 256, 'A module file can contain up to 5,000 blocks and 256 nested levels.');
    check(typeof b?.type === 'string' && /^[A-Za-z][A-Za-z0-9_]*$/.test(b.type), 'Invalid block in module.');
    check(!b.fields || (typeof b.fields === 'object' && !Array.isArray(b.fields)), 'Invalid module fields.');
    visit(b);
    for (const socket of Object.values(b.inputs ?? {})) {
      if (!socket) continue;
      if (Array.isArray(socket)) socket.forEach(child => traverse(child, depth + 1));
      else if ('type' in socket) traverse(socket as AstBlock, depth + 1);
      else {
        if (socket.block) traverse(socket.block, depth + 1);
        if (socket.shadow) traverse(socket.shadow as AstBlock, depth + 1);
      }
    }
    if (b.next) traverse(b.next.block, depth + 1);
  }
  root.forEach(b => traverse(b, 0));
}

function variableField(b: AstBlock) {
  return b.type === 'eidovel_set' ? 'NAME' : b.type === 'variables_get' || b.type === 'variables_set' ? 'VAR' : undefined;
}

/** Collect the transitive closure without copying unrelated code, datasets or files. */
function dependencies(state: WorkspaceState, name: string) {
  const top = state.blocks?.blocks ?? [];
  const modules = moduleDefinitions(top), components = componentDefinitions(top);
  const definitions = new Set<AstBlock>(), visiting = new Set<AstBlock>();
  const variables = new Set<string>();
  function collect(key: string, isComponent = false) {
    const def = (isComponent ? components : modules).get(key);
    check(def, 'Missing definition for "' + key + '".');
    check(!visiting.has(def) && visiting.size < 32, 'Recursive or excessively nested module dependency.');
    if (definitions.has(def)) return;
    check(definitions.size < 256 && !def.next, 'Invalid module definition or too many dependencies.');
    definitions.add(def);
    visiting.add(def);
    walk([def], b => {
      if (uses.includes(b.type) || b.type === componentUse) collect(nameOf(b), b.type === componentUse);
      const field = variableField(b);
      const value = field && b.fields?.[field];
      if (typeof value === 'object' && value && 'id' in value) variables.add(String(value.id));
      else if (typeof value === 'string') variables.add(value);
    });
    visiting.delete(def);
  }
  collect(name);
  return {
    blocks: { languageVersion: 0, blocks: [...definitions] },
    variables: (state.variables ?? []).filter(v => variables.has(v.id) || variables.has(v.name)),
  };
}

function checkModel(text: string | undefined) {
  if (text === undefined) return;
  check(typeof text === 'string' && text.length <= MODEL_FILE_MAX_BYTES, 'Invalid companion model or file larger than 32 MiB.');
  let format: unknown;
  try { format = canonicalFormat(JSON.parse(text)?.format); } catch { /* checked below */ }
  check(format === 'eidovel.model' || format === 'eidovel.weights', 'Choose a Eidovel model or weights file.');
}

export function listModuleNames(state: WorkspaceState): string[] {
  return (state.blocks?.blocks ?? []).filter(b => b.type === definition).map(nameOf).filter(Boolean);
}

export function exportModule(state: WorkspaceState, name: string, modelText?: string): string {
  checkModel(modelText);
  const data = dependencies(state, name.trim());
  walk(data.blocks.blocks, () => {});
  check(JSON.stringify(data).length <= maxBytes, 'Module definitions exceed 4 MiB.');
  const file: ModuleFile = { format: 'eidovel.module', version: 1, name: name.trim(), state: data, modelText };
  return JSON.stringify(file);
}

function unique(original: string, used: Set<string>) {
  let name = original, i = 1;
  while (used.has(name)) name = original + ' ' + ++i;
  used.add(name);
  return name;
}

export function importModule(state: WorkspaceState, text: string, rename?: string) {
  check(typeof text === 'string' && text.length <= maxBytes + 2 * MODEL_FILE_MAX_BYTES, 'The module file is too large.');
  let file: ModuleFile;
  try { file = JSON.parse(text); }
  catch { throw new EidovelError('Choose a valid Eidovel module JSON file.'); }
  check(canonicalFormat(file?.format) === 'eidovel.module' && file.version === 1 && typeof file.name === 'string', 'Unsupported Eidovel module format.');
  const roots = file.state?.blocks?.blocks;
  upgradeBlockTypes(roots);
  check(Array.isArray(roots) && roots.length > 0 && roots.every(b => b?.type === definition || b?.type === component),
    'A module can contain only module and component definitions.');
  check(Array.isArray(file.state.variables) && file.state.variables.every(v => typeof v?.id === 'string' && typeof v.name === 'string'),
    'Invalid module variables.');
  walk(roots, () => {});
  check(JSON.stringify(file.state).length <= maxBytes, 'Module definitions exceed 4 MiB.');
  checkModel(file.modelText);
  const data = dependencies(file.state, file.name);
  check(roots.length === data.blocks.blocks.length, 'The file contains unrelated definitions.');
  const top = state.blocks?.blocks ?? [];
  const modules = new Set(listModuleNames(state));
  const components = new Set(top.filter(b => b.type === component).map(nameOf));
  const name = (rename ?? file.name).trim();
  check(name && !modules.has(name), 'Choose a unique name for this module.');
  const moduleNames = new Map<string, string>(), componentNames = new Map<string, string>();
  for (const def of data.blocks.blocks) {
    const key = nameOf(def);
    if (def.type === definition) moduleNames.set(key, unique(key === file.name ? name : key, modules));
    else componentNames.set(key, unique(key, components));
  }

  const variables = [...state.variables ?? []];
  const ids = new Set(variables.map(v => v.id));
  const names = new Set(variables.map(v => v.name.toLowerCase()));
  const existing = (state.blocks?.blocks ?? []) as (AstBlock & { x?: number })[];
  let nextX = 40;
  for (const b of existing) nextX = Math.max(nextX, (Number(b.x) || 0) + 680);
  // Existing programs can be larger than an individual library file.
  const pending: unknown[] = [top];
  while (pending.length) {
    const item = pending.pop();
    if (item && typeof item === 'object') {
      if ('id' in item && typeof item.id === 'string') ids.add(item.id);
      for (const value of Object.values(item)) if (value && typeof value === 'object') pending.push(value);
    }
  }
  let serial = 0;
  const fresh = () => {
    let id: string;
    do { id = 'module_import_' + ++serial; } while (ids.has(id));
    ids.add(id);
    return id;
  };
  const vars = new Map<string, string>();
  for (const v of data.variables) {
    const id = fresh();
    let label = v.name, i = 1;
    while (names.has(label.toLowerCase())) label = v.name + ' ' + ++i;
    names.add(label.toLowerCase());
    variables.push({ id, name: label });
    vars.set(v.id, id);
    vars.set(v.name, id);
  }
  walk(data.blocks.blocks, b => {
    b.id = fresh();
    const key = nameOf(b);
    if (b.type === definition || uses.includes(b.type)) b.fields!.NAME = moduleNames.get(key);
    if (b.type === component || b.type === componentUse) b.fields!.NAME = componentNames.get(key);
    const field = variableField(b);
    if (field) {
      const raw = b.fields?.[field];
      const id = vars.get(String(raw && typeof raw === 'object' && 'id' in raw ? raw.id : raw));
      check(id, 'Missing variable in the module file.');
      b.fields![field] = { id };
    }
  });
  const appended = data.blocks.blocks.map((b, i) => ({ ...b, x: nextX + i * 680, y: 40 }));
  const merged: WorkspaceState = {
    ...state, variables,
    blocks: { languageVersion: 0, ...state.blocks, blocks: [...top, ...appended] },
  };
  return { state: merged, name, modelText: file.modelText };
}
