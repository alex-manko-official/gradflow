import { useEffect, useRef, useState } from 'react';
import { ChevronDown, Download, Maximize, Minus, Plus, Redo2, Trash2, Undo2, Upload } from 'lucide-react';
import * as Blockly from 'blockly';

export function useCompact(query: string) {
  const [compact, setCompact] = useState(() => matchMedia(query).matches);
  useEffect(() => {
    const media = matchMedia(query);
    const sync = () => setCompact(media.matches);
    sync();
    media.addEventListener('change', sync);
    return () => media.removeEventListener('change', sync);
  }, [query]);
  return compact;
}

type ProjectProps = {
  name: string;
  example?: string;
  rename: (name: string) => void;
  save: () => void;
  locked: boolean;
  archiving: boolean;
  fileCount: number;
  download: () => void;
  upload: () => void;
  clear: () => void;
};

export function ProjectMenu({name, example, rename, save, locked, archiving, fileCount, download, upload, clear}: ProjectProps) {
  const [open, show] = useState(false);
  const [confirm, ask] = useState(false);
  const host = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const close = () => {
    show(false);
    ask(false);
  };
  useEffect(() => {
    if (!open) return;
    const dismiss = (event: Event) => {
      if (!host.current?.contains(event.target as Node)) {
        // Commit a rename before dismissing the popover on an outside pointer press.
        host.current?.querySelector('input')?.blur();
        close();
      }
    };
    document.addEventListener('pointerdown', dismiss);
    document.addEventListener('focusin', dismiss);
    return () => {
      document.removeEventListener('pointerdown', dismiss);
      document.removeEventListener('focusin', dismiss);
    };
  }, [open]);
  function choose(action: () => void) {
    close();
    trigger.current?.focus();
    action();
  }
  return <div className="project-field" ref={host} onKeyDown={event => {
    if (open && event.key === 'Escape') {
      event.preventDefault();
      event.stopPropagation();
      if (event.target instanceof HTMLInputElement) event.target.blur();
      close();
      trigger.current?.focus();
    }
  }}>
    <button className="project-trigger" type="button" ref={trigger} title="Project name, import and export"
      aria-label={'Project menu, ' + (name || 'Untitled')} aria-expanded={open} onClick={() => open ? close() : show(true)}>
      <span>{name || 'Untitled'}</span><ChevronDown size={16}/>
    </button>
    {open && <div className="project-popover" role="group" aria-label="Project actions">
      <label>Project name
        <input aria-label="Project name" spellCheck={false} value={name} onChange={e => rename(e.target.value)}
          onBlur={save} onKeyDown={e => {
            if (e.key === 'Enter' && !e.nativeEvent.isComposing) { e.currentTarget.blur(); close(); trigger.current?.focus(); }
          }}/>
        {example && <span className="source-example">Example · {example}</span>}
      </label>
      <button disabled={locked} onClick={() => choose(upload)}><Upload/>Import project</button>
      <button disabled={locked || archiving} onClick={() => choose(download)}
        title={'Download blocks and ' + fileCount + ' files in one .gradflow.json'}>
        <Download/>{archiving ? 'Preparing snapshots…' : 'Export project'}
      </button>
      {confirm ? <div className="project-confirm">
        <p>Clear all blocks from this project?</p>
        <button onClick={() => ask(false)}>Cancel</button>
        <button disabled={locked} className="danger" onClick={() => choose(clear)}>Clear blocks</button>
      </div> : <button disabled={locked} className="danger" onClick={() => ask(true)}><Trash2/>Clear workspace</button>}
    </div>}
  </div>;
}

export function HistoryControls({ws}: {ws: Blockly.WorkspaceSvg}) {
  const [history, update] = useState({undo: false, redo: false});
  useEffect(() => {
    function refresh() {
      const undo = !!ws.getUndoStack().length;
      const redo = !!ws.getRedoStack().length;
      update(old => old.undo === undo && old.redo === redo ? old : {undo, redo});
    }
    refresh();
    ws.addChangeListener(refresh);
    return () => ws.removeChangeListener(refresh);
  }, [ws]);
  return <div className="history-tools">
    <button type="button" className="icon-btn" title="Undo (Ctrl+Z)" aria-label="Undo"
      disabled={!history.undo} onClick={() => ws.undo(false)}><Undo2/></button>
    <button type="button" className="icon-btn" title="Redo (Ctrl+Y)" aria-label="Redo"
      disabled={!history.redo} onClick={() => ws.undo(true)}><Redo2/></button>
  </div>;
}

export function CanvasScale({ws}: {ws: Blockly.WorkspaceSvg}) {
  const [percent, setPercent] = useState(Math.round(ws.scale * 100));
  useEffect(() => {
    const update = () => setPercent(Math.round(ws.scale * 100));
    update();
    ws.addChangeListener(update);
    return () => ws.removeChangeListener(update);
  }, [ws]);
  return <div className="canvas-scale" role="group" aria-label="Workspace zoom">
    <button title="Zoom out" aria-label="Zoom out" disabled={ws.scale <= .4} onClick={() => ws.zoomCenter(-1)}><Minus/></button>
    <button className="scale-value" title="Reset zoom" onClick={() => {ws.setScale(1); ws.scrollCenter()}}>{percent}%</button>
    <button title="Zoom in" aria-label="Zoom in" disabled={ws.scale >= 2} onClick={() => ws.zoomCenter(1)}><Plus/></button>
    <button title="Fit all blocks" aria-label="Fit all blocks" onClick={() => ws.zoomToFit()}><Maximize/></button>
  </div>;
}

// Keep width adjustments local to the inspector. Blockly and the chart surfaces
// already observe their own bounds and can redraw independently of the program.
export function PanelDivider() {
  const grip = useRef<HTMLDivElement>(null);
  const drag = useRef<{x: number; width: number}>();
  const [size, setSize] = useState({current: 340, max: 760});
  const maxWidth = () => Math.min(760, Math.max(340, window.innerWidth - 620));
  useEffect(() => {
    const panel = grip.current!.parentElement!;
    const sync = () => {
      if (panel.clientWidth) setSize({current: panel.offsetWidth, max: maxWidth()});
    };
    const observer = new ResizeObserver(sync);
    observer.observe(panel);
    window.addEventListener('resize', sync);
    return () => { observer.disconnect(); window.removeEventListener('resize', sync); };
  }, []);
  const resize = (width?: number) => {
    const style = grip.current!.parentElement!.style;
    if (width === undefined) style.removeProperty('--preferred-width');
    else style.setProperty('--preferred-width', Math.round(Math.max(340, Math.min(maxWidth(), width))) + 'px');
  };
  return <div ref={grip} className="panel-divider" role="separator" aria-orientation="vertical" tabIndex={0}
    aria-label="Output panel width" aria-valuenow={size.current} aria-valuemin={340} aria-valuemax={size.max}
    aria-valuetext={size.current + ' pixels'} title="Drag to resize. Double-click to reset."
    onPointerDown={e => {
      if (e.button !== 0) return;
      e.currentTarget.setPointerCapture(e.pointerId);
      drag.current = {x: e.clientX, width: e.currentTarget.parentElement!.offsetWidth};
    }}
    onPointerMove={e => {
      if (drag.current && e.currentTarget.hasPointerCapture(e.pointerId)) {
        resize(drag.current.width + drag.current.x - e.clientX);
      }
    }}
    onLostPointerCapture={() => {drag.current = undefined}}
    onDoubleClick={() => resize()}
    onKeyDown={e => {
      if (e.key === 'ArrowLeft') resize(size.current + 24);
      else if (e.key === 'ArrowRight') resize(size.current - 24);
      else if (e.key === 'Home') resize(340);
      else if (e.key === 'End') resize(maxWidth());
      else if (e.key === 'Enter') resize();
      else return;
      e.preventDefault();
      e.stopPropagation();
    }}/>;
}
