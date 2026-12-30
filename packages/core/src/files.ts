import { EidovelError, isModel, StopSignal, type Model, type Value } from './ir';
import { parseDataFile, exportDataFile } from './table';
import { MODEL_FILE_MAX_BYTES, restoreModel, restoreWeights, serializeModel, serializeWeights } from './modelFile';

import type { DataFormat } from './dataFiles';
export type { DataFormat };
export type FileKind = DataFormat | 'model' | 'weights';
export type FileRequest = { name: string; kind: FileKind | 'auto'; blockId: string };
export type ProgramFile = { name: string; text: string };
export interface FileHost {
  onReadFile?: (request: FileRequest) => Promise<ProgramFile>;
  onWriteFile?: (file: ProgramFile, blockId: string) => void;
}

export const DATA_FILE_MAX_BYTES = 8 * 1024 * 1024;
export const extensions: Record<FileKind, string> = {
  csv: '.csv', txt: '.txt', json: '.json', model: '.eidovel.model.json', weights: '.eidovel.weights.json',
};

export function fileKind(name: string): FileKind | undefined {
  const lower = name.toLowerCase();
  if (lower.endsWith(extensions.model) || lower.endsWith('.gradflow.model.json')) return 'model';
  if (lower.endsWith(extensions.weights) || lower.endsWith('.gradflow.weights.json')) return 'weights';
  if (lower.endsWith('.csv')) return 'csv';
  if (lower.endsWith('.txt')) return 'txt';
  if (lower.endsWith('.json')) return 'json';
  return undefined;
}

export function acceptsFile(request: FileRequest, name: string): boolean {
  const kind = fileKind(name);
  if (!kind) return false;
  if (request.kind === 'auto') return kind !== 'weights' && kind !== 'model';
  return request.kind === kind || (kind === 'json' && (request.kind === 'weights' || request.kind === 'model'));
}

export function fileSizeLimit(kind: FileKind): number {
  return kind === 'csv' ? 128 * 1024 * 1024 : kind === 'model' || kind === 'weights' ? MODEL_FILE_MAX_BYTES : DATA_FILE_MAX_BYTES;
}

export function checkFileName(value: Value, blockId?: string): string {
  if (typeof value !== 'string' || /[\\/:*?"<>|\x00-\x1f]/.test(value) || /^\.{1,2}$/.test(value.trim())) {
    throw new EidovelError('Use a filename without a folder path.', { blockId });
  }
  return value.trim();
}

function checkSize(file: ProgramFile, kind: FileKind, blockId: string) {
  const max = fileSizeLimit(kind);
  if (new TextEncoder().encode(file.text).byteLength > max) {
    throw new EidovelError(`This file exceeds the ${max / 1048576} MiB limit.`, { blockId });
  }
}

export function dataFormat(raw: unknown, blockId: string): DataFormat {
  if (raw === 'csv' || raw === 'txt' || raw === 'json') return raw;
  throw new EidovelError('Choose CSV, JSON or TXT.', { blockId });
}

function rethrow(error: unknown, blockId: string): never {
  if (error instanceof StopSignal) throw error;
  if (error instanceof EidovelError && error.blockId) throw error;
  throw new EidovelError(error instanceof Error ? error.message : String(error), {
    blockId, hint: error instanceof EidovelError ? error.hint : undefined,
  });
}

/** The interpreter only sees files explicitly supplied by its host. No paths or network reads. */
export async function readProgramFile(
  host: FileHost, request: FileRequest, track: (model: Model) => void,
  isStopped: () => boolean, target?: Model,
): Promise<Value> {
  const { blockId } = request;
  if (!host.onReadFile) throw new EidovelError('This program needs a file. Open it in Studio.', { blockId });
  try {
    const file = await host.onReadFile(request);
    if (isStopped()) throw new StopSignal();
    if (!acceptsFile(request, file.name)) throw new EidovelError('The selected file has the wrong format.', { blockId });
    const kind = request.kind === 'auto' ? fileKind(file.name)! : request.kind;
    checkSize(file, kind, blockId);
    if (kind === 'model' || kind === 'weights') {
      if (kind === 'weights' && !target) throw new EidovelError('Connect a compiled model first.', { blockId });
      const model = kind === 'model' ? await restoreModel(file.text, blockId) : await restoreWeights(target!, file.text, blockId);
      // Track before returning so Stop during an async import also releases the weights.
      track(model);
      if (isStopped()) throw new StopSignal();
      return model;
    }
    return parseDataFile(file.text, kind, blockId);
  } catch (e) { rethrow(e, blockId); }
}

/** Keep an explicit compatible model filename so old programs can read it back. */
export function outputFileName(name: string, kind: FileKind): string {
  const ext = extensions[kind];
  if (name.toLowerCase().endsWith(ext) ||
      ((kind === 'model' || kind === 'weights') && fileKind(name) === kind)) return name;
  return name.replace(/(?:\.(?:eidovel|gradflow)\.(?:model|weights))?\.(csv|json|txt)$/i, '') + ext;
}

export async function writeProgramFile(
  host: FileHost, name: string, value: Value, kind: FileKind, blockId: string, isStopped: () => boolean,
): Promise<string> {
  if (!host.onWriteFile) throw new EidovelError('This program needs a file output. Open it in Studio.', { blockId });
  if (!name) throw new EidovelError('Enter a filename for the result.', { blockId });
  const filename = outputFileName(name, kind);
  if (fileKind(filename) !== kind) throw new EidovelError('That filename is reserved for a model or weights.', { blockId });
  try {
    let text: string;
    if (kind === 'model' || kind === 'weights') {
      if (!isModel(value)) throw new EidovelError('Connect a trained model to save it.', { blockId });
      text = await (kind === 'model' ? serializeModel(value, blockId) : serializeWeights(value, blockId));
    } else {
      text = exportDataFile(value, kind, blockId);
    }
    if (isStopped()) throw new StopSignal();
    const file = { name: filename, text };
    checkSize(file, kind, blockId);
    host.onWriteFile(file, blockId);
    return filename;
  } catch (e) { rethrow(e, blockId); }
}
