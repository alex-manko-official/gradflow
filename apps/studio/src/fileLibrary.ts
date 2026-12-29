import { useCallback, useRef, useState } from 'react';
import { alternateModelName, checkFileName, extensions, fileKind, fileSizeLimit, PROJECT_FILES, PROJECT_FILE_BYTES,
  type FileKind, type FileRequest, type ProgramFile, type ProjectFile } from '@eidovel/core';

export type StudioFile = ProjectFile & {
  kind: FileKind;
  size: number;
};

export interface PendingFile extends FileRequest {
  choose: (file: StudioFile) => void;
}

export function bytes(size: number) {
  if (size < 1024) return size + ' B';
  if (size < 1048576) return (size / 1024).toFixed(1) + ' KiB';
  return (size / 1048576).toFixed(1) + ' MiB';
}

/** Keep inputs and results in this tab, separate from the autosaved program.
 * Reads after writes must see changes immediately, even in one interpreter tick.
 */
export function useFileLibrary() {
  const store = useRef(new Map<string, StudioFile>());
  const [files, setFiles] = useState<StudioFile[]>([]);
  const [unseen, setUnseen] = useState(false);
  const find = useCallback((name: string) =>
    store.current.get(name) ?? store.current.get(alternateModelName(name)), []);
  const remove = useCallback((name: string) => {
    store.current.delete(name);
    setFiles(Array.from(store.current.values()).reverse());
  }, []);
  const replace = useCallback((validated: ProjectFile[]) => {
    // parseProject already verified the full library. Commit it in one render.
    const restored = validated.map(file => ({ ...file, kind: fileKind(file.name)!,
      size: new TextEncoder().encode(file.text).length }));
    store.current = new Map(restored.map(file => [file.name, file]));
    setFiles(restored.reverse());
    setUnseen(restored.length > 0);
  }, []);
  const put = useCallback((file: ProgramFile, source: StudioFile['source']) => {
    let name = checkFileName(file.name);
    const kind = fileKind(name);
    if (!kind) throw new Error('Choose a CSV, JSON, TXT or Eidovel model file.');
    const current = store.current;
    if (source === 'snapshot') {
      const duplicate = [...current.values()].find(f => f.source !== 'snapshot' && f.kind === kind && f.text === file.text);
      if (duplicate) return duplicate;
      // Avoid replacing uploaded inputs or explicit program outputs.
      const ext = extensions[kind], stem = name.slice(0, -ext.length);
      for (let i = 1; current.has(name) && current.get(name)?.source !== 'snapshot'; i++) {
        name = stem + '.snapshot' + (i === 1 ? '' : '-' + i) + ext;
      }
    }
    const existing = current.get(name);
    if (source === 'example' && existing) return existing;
    if (existing && source !== 'example' && source !== 'snapshot' &&
        (source !== 'result' || !['result', 'snapshot'].includes(existing.source))) {
      if (existing.text === file.text) return existing;
      throw new Error(`“${name}” is already in Files. Remove it first or use a different name.`);
    }
    const size = new TextEncoder().encode(file.text).length;
    if (size > fileSizeLimit(kind)) throw new Error(`${name} exceeds ${bytes(fileSizeLimit(kind))}.`);
    const used = Array.from(current.values()).reduce((sum, item) => sum + item.size, 0) - (existing?.size ?? 0);
    if (used + size > PROJECT_FILE_BYTES || (!existing && current.size >= PROJECT_FILES)) {
      throw new Error('Files is full. Download your results, then remove unused files.');
    }
    const item: StudioFile = { name, kind, size, source, text: file.text };
    current.delete(name);
    current.set(name, item);
    setFiles(Array.from(current.values()).reverse());
    if (source === 'result' || source === 'snapshot') setUnseen(true);
    return item;
  }, []);
  return { files, find, put, remove, replace, unseen, setUnseen };
}
export type FileLibrary = ReturnType<typeof useFileLibrary>;

export async function uploadFile(file: File, put: FileLibrary['put']) {
  const kind = fileKind(file.name);
  if (!kind) throw new Error('Choose a CSV, JSON, TXT or Eidovel model file.');
  if (file.size > fileSizeLimit(kind)) throw new Error(`${file.name} exceeds ${bytes(fileSizeLimit(kind))}.`);
  const buffer = await file.arrayBuffer();
  let text: string;
  try { text = new TextDecoder('utf-8', { fatal: true }).decode(buffer); }
  catch { throw new Error(`Save ${file.name} as UTF-8 before adding it.`); }
  return put({ name: file.name, text }, 'upload');
}

export function downloadFile(file: StudioFile) {
  const type = file.kind === 'csv' ? 'text/csv' : file.kind === 'txt' ? 'text/plain' : 'application/json';
  const url = URL.createObjectURL(new Blob([file.text], { type: type + ';charset=utf-8' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = file.name;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
