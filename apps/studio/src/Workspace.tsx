import { useEffect, useRef, useState } from 'react';
import * as Blockly from 'blockly';
import { defineGradflowBlocks } from './blocks';
import { spawnBlock } from './spawn';
import { defineTheme, COLORS } from './theme';

const DRAG_MIME = 'text/gradflow-block';

export interface WorkspaceHandle {
  workspace: Blockly.WorkspaceSvg | null;
  /** Serialise the current program to Blockly JSON. */
  save: () => unknown;
  /** Load a Blockly JSON workspace. */
  load: (state: unknown) => void;
  /** Clear highlight and error marks. */
  clearMarks: () => void;
  highlight: (blockId: string | null) => void;
  markError: (blockId: string | null) => void;
}

interface Props {
  onWorkspaceReady: (ws: Blockly.WorkspaceSvg) => void;
  onHandle: (handle: WorkspaceHandle) => void;
  onChanged: () => void;
}

let blocksDefined = false;

export default function Workspace({ onWorkspaceReady, onHandle, onChanged }: Props) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const wsRef = useRef<Blockly.WorkspaceSvg | null>(null);
  const [error, setError] = useState<string | null>(null);
  const callbacksRef = useRef({ onWorkspaceReady, onHandle, onChanged });
  callbacksRef.current = { onWorkspaceReady, onHandle, onChanged };

  useEffect(() => {
    if (!hostRef.current) return;
    // React StrictMode mounts effects twice in development: block definitions
    // live in a module-level registry, so define them exactly once.
    if (!blocksDefined) {
      defineGradflowBlocks();
      blocksDefined = true;
    }
    const theme = defineTheme();

    try {
      const ws = Blockly.inject(hostRef.current, {
        renderer: 'zelos',
        theme,
        trashcan: true,
        sounds: false,
        maxTrashcanContents: 10,
        zoom: {
          controls: true,
          wheel: true,
          startScale: 0.9,
          maxScale: 2,
          minScale: 0.4,
          scaleSpeed: 1.1,
        },
        move: { scrollbars: true, drag: true, wheel: true },
        grid: { spacing: 24, length: 2, colour: '#D9D1C2', snap: false },
        toolbox: { kind: 'categoryToolbox', contents: [] },
        media: './blockly-media/',
      });
      wsRef.current = ws;

      const unhighlight = () => {
        ws.highlightBlock(null);
        for (const b of ws.getAllBlocks(false)) b.setWarningText(null, 'gradflow');
      };

      const handle: WorkspaceHandle = {
        workspace: ws,
        save: () => Blockly.serialization.workspaces.save(ws),
        load: (state) => {
          Blockly.Events.disable();
          try {
            ws.clear();
            Blockly.serialization.workspaces.load(state as object, ws, { recordUndo: false });
          } finally {
            Blockly.Events.enable();
          }
          ws.zoomToFit();
        },
        clearMarks: unhighlight,
        highlight: (blockId) => {
          ws.highlightBlock(blockId);
        },
        markError: (blockId) => {
          ws.highlightBlock(null);
          if (!blockId) return;
          const block = ws.getBlockById(blockId);
          if (block) {
            block.setWarningText('Error — see the console', 'gradflow');
            block.select();
          }
        },
      };
      callbacksRef.current.onHandle(handle);
      callbacksRef.current.onWorkspaceReady(ws);

      const onChange = (ev: Blockly.Events.Abstract) => {
        const e = ev as unknown as { isUiEvent?: boolean; type?: string };
        // UI-only events (select, viewport move, tooltip) should not trigger saves/py regen.
        if (e.isUiEvent) return;
        callbacksRef.current.onChanged();
      };
      ws.addChangeListener(onChange);

      return () => {
        ws.removeChangeListener(onChange);
        ws.dispose();
        wsRef.current = null;
      };
    } catch (e) {
      setError(String((e as Error).message ?? e));
    }
  }, []);

  if (error) {
    return (
      <div className="workspace-error">
        <h2>Blockly failed to start</h2>
        <pre>{error}</pre>
      </div>
    );
  }
  return (
    <div
      ref={hostRef}
      className="workspace-host"
      aria-label="Block workspace"
      onDragOver={(e) => {
        if (e.dataTransfer.types.includes(DRAG_MIME)) {
          e.preventDefault();
          e.dataTransfer.dropEffect = 'copy';
        }
      }}
      onDrop={(e) => {
        const type = e.dataTransfer.getData(DRAG_MIME);
        if (!type || !wsRef.current) return;
        e.preventDefault();
        const id = spawnBlock(wsRef.current, type, { clientX: e.clientX, clientY: e.clientY });
        if (id) callbacksRef.current.onChanged();
      }}
    />
  );
}

export const BLOCK_COLOURS = COLORS;
