import { canonicalFormat, upgradeBlockTypes } from './compatibility';
import { EidovelError, isDictionary, isModel, isReport, isTable, type Model, type Value } from './ir';
import { checkFileName, fileKind, fileSizeLimit, type ProgramFile } from './files';
import { exportDataFile } from './dataFiles';
import { serializeModel } from './modelFile';
import type { WorkspaceState } from './interpreter';

export const PROJECT_FILES = 100;
export const PROJECT_FILE_BYTES = 192 * 1024 * 1024;
// Room for escaping file contents inside JSON, plus workspace state.
export const PROJECT_MAX_BYTES = 400 * 1024 * 1024;
export type ProjectFile = ProgramFile & { source: 'upload' | 'result' | 'example' | 'snapshot' };
export interface Project {
  format: 'eidovel-project';
  version: 1 | 2;
  name: string;
  state: WorkspaceState;
  files?: ProjectFile[];
}

const bytes = (text: string) => new TextEncoder().encode(text).byteLength;
function check(condition: unknown, message: string): asserts condition {
  if (!condition) throw new EidovelError(message);
}
function checkedFiles(files: unknown): ProjectFile[] {
  check(Array.isArray(files) && files.length <= PROJECT_FILES, 'A project supports up to 100 files.');
  const names = new Set<string>();
  let total = 0;
  return files.map(entry => {
    check(entry && typeof entry.text === 'string' && typeof entry.name === 'string' &&
      ['upload', 'result', 'example', 'snapshot'].includes(entry.source), 'Invalid project file.');
    const { name, text, source } = entry;
    const kind = fileKind(name);
    check(name === checkFileName(name) && kind && !names.has(name), 'Invalid or duplicate project filename.');
    names.add(name);
    const size = bytes(text);
    check(size <= fileSizeLimit(kind), `${name} exceeds the file size limit.`);
    total += size;
    check(total <= PROJECT_FILE_BYTES, 'The project library exceeds 192 MiB.');
    return { name, text, source };
  });
}

/** Retain the original format for blocks-only programs. Files are ordinary
 * program inputs and are decoded by the host only when a read block runs.
 */
export function serializeProject(name: string, state: WorkspaceState, files: readonly ProjectFile[] = []): string {
  const value: Project = files.length
    ? { format: 'eidovel-project', version: 2, name, state, files: checkedFiles(files) }
    : { format: 'eidovel-project', version: 1, name, state };
  const text = JSON.stringify(value, null, files.length ? undefined : 2);
  check(bytes(text) <= PROJECT_MAX_BYTES, 'Project exceeds 400 MiB. Remove large files and export again.');
  return text;
}

export function parseProject(text: string): Project {
  check(bytes(text) <= PROJECT_MAX_BYTES, 'Project exceeds 400 MiB.');
  let value: Project;
  try { value = JSON.parse(text); }
  catch { throw new EidovelError('Choose a valid Eidovel project JSON file.'); }
  check(canonicalFormat(value?.format) === 'eidovel-project' && (value.version === 1 || value.version === 2),
    'Unsupported Eidovel project format.');
  const { state, version } = value;
  check(state && typeof state === 'object' && !Array.isArray(state) &&
    (!state.blocks || Array.isArray(state.blocks.blocks)), 'Invalid project workspace.');
  upgradeBlockTypes(state.blocks?.blocks);
  const name = typeof value.name === 'string' ? value.name : 'Imported program';
  const base = { format: 'eidovel-project' as const, name, state, version };
  return version === 1 ? base : { ...base, files: checkedFiles(value.files) };
}

/** Snapshot only portable data. Model variables hold live native tensors until
 * runner.dispose(), so callers must await this operation before disposal.
 */
export async function collectProjectFiles(
  values: ReadonlyMap<string, Value>,
  models: Iterable<Model>,
  put: (file: ProjectFile) => void,
  active: () => boolean = () => true,
  onModel?: (model: Model, text: string) => void,
): Promise<string[]> {
  const warnings: string[] = [];
  const seen = new Set<Value>();
  const names = new Set<string>();
  const visit = async (label: string, value: Value) => {
    // Wide numeric source tables stay in Files. Avoid making a second multi-megabyte CSV for every read.
    if (seen.has(value) || isTable(value) && value.columns.length * value.rows.length > 2_000_000) return;
    if (isModel(value)) {
      if (value.status !== 'trained' || !value.native) return;
    } else if (!isDictionary(value) && !isTable(value) && !isReport(value)) return;
    seen.add(value);
    const ext = isModel(value) ? '.eidovel.model.json' : isDictionary(value) ? '.json' : '.csv';
    const stem = label.trim().replace(/[\\/:*?"<>|\x00-\x1f]/g, '_').slice(0, 100) || 'value';
    let name = stem + ext;
    for (let i = 2; names.has(name); i++) name = stem + '-' + i + ext;
    names.add(name);
    try {
      const text = isModel(value) ? await serializeModel(value) :
        exportDataFile(value, isDictionary(value) ? 'json' : 'csv');
      if (active()) put({ name, text, source: 'snapshot' });
      if (isModel(value) && active()) onModel?.(value,text);
    } catch (e) {
      warnings.push(`${name} · ${(e as Error).message}`);
    }
  };
  for (const [label, value] of values) {
    if (!active()) return warnings;
    await visit(label, value);
  }
  for (const model of models) {
    if (!active()) break;
    await visit('model', model);
  }
  return warnings;
}
