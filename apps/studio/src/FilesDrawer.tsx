import { useEffect, useRef } from 'react';
import FilesPanel, { type FilePanelProps } from './FilesPanel';
import { bytes } from './fileLibrary';

export default function FilesDrawer({ close, openData, ...panel }: FilePanelProps & { close: () => void; openData?:()=>void }) {
  const ref = useRef<HTMLDialogElement>(null);
  const waiting = !!(panel.image || panel.pending);
  const files = panel.library.files;
  useEffect(() => {
    const drawer = ref.current!;
    drawer.showModal();
    return () => drawer.close();
  }, []);
  return (
    <dialog ref={ref} className="files-drawer" aria-labelledby="files-title"
      onCancel={e => { e.preventDefault(); close(); }}
      onClick={e => {
        if (!waiting && e.target === e.currentTarget && e.clientX >= e.currentTarget.getBoundingClientRect().right) close();
      }}>
      <header className="drawer-heading">
        <div>
          <h2 id="files-title">Files</h2>
          <span>{files.length} {files.length === 1 ? 'file' : 'files'} · {bytes(files.reduce((n, file) => n + file.size, 0))}</span>
        </div>
        {!waiting && openData && files.some(f=>f.kind==='csv') && <button className="tool-btn" onClick={openData}>Open Data</button>}
        <button type="button" className="tool-btn" onClick={close} title="Escape">
          {waiting ? 'Stop & close' : 'Close'} <span aria-hidden>×</span>
        </button>
      </header>
      <div className="drawer-scroll" key={panel.image?.request.blockId ?? panel.pending?.blockId ?? 'files'}>
        <FilesPanel {...panel} />
      </div>
    </dialog>
  );
}
