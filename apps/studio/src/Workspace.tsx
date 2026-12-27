import { useEffect, useRef, useState } from 'react';
import * as Blockly from 'blockly';
import { defineGradflowBlocks } from './blocks';
import { buildPaletteToolbox } from './toolbox';
import { defineTheme } from './theme';

/** Preview scale for the palette flyout: readable cards, independent of workspace zoom. */
const FLYOUT_PREVIEW_SCALE = 0.82;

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
    const toolbox = buildPaletteToolbox();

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
        toolbox,
        media: './blockly-media/',
      });
      wsRef.current = ws;

      // Palette flyout shows real Blockly blocks like Scratch's palette. Two
      // tweaks make it behave the way a block palette should:
      // - autoClose stays true so clicking a flyout block adds it to the
      //   workspace (Blockly's native "click to copy" gesture);
      // - the flyout keeps a steady preview scale instead of following the
      //   workspace zoom, so previews stay readable when you zoom in/out.
      const flyout = ws.getFlyout();
      // getFlyoutScale exists on Blockly's flyout classes but not on IFlyout.
      const scaleable = flyout as unknown as { getFlyoutScale?: () => number } | null;
      if (scaleable) {
        scaleable.getFlyoutScale = () => FLYOUT_PREVIEW_SCALE;
      }
      // Flyout reflows whenever blocks change or the window resizes; re-run
      // it once after injection so the preview scale applies from the start.
      requestAnimationFrame(() => {
        try {
          ws.getFlyout()?.reflow();
        } catch {
          /* flyout not ready */
        }
      });

      // Click (not drag) on a flyout block: Blockly's native autoClose creates
      // the copy at the block's flyout coordinates (near the workspace's
      // top-left corner). Move that fresh block to the centre of the visible
      // workspace instead, matching the old palette's "click to add at the
      // centre" behaviour. A drag moves the block under the cursor within the
      // same pointer event that created it, so on the next frame a block that
      // is still at its creation spot and not being dragged was a click.
      const baseCreateBlock = flyout?.createBlock.bind(flyout);
      if (flyout && baseCreateBlock) {
        flyout.createBlock = (original: Blockly.BlockSvg) => {
          const created = baseCreateBlock(original);
          const spawnX = created.getRelativeToSurfaceXY().x;
          const spawnY = created.getRelativeToSurfaceXY().y;
          requestAnimationFrame(() => {
            try {
              if (created.isDeadOrDying() || created.isInFlyout || created.getParent()) return;
              if (ws.isDragging()) return;
              const xy = created.getRelativeToSurfaceXY();
              if (Math.abs(xy.x - spawnX) > 1 || Math.abs(xy.y - spawnY) > 1) return;
              const m = ws.getMetricsManager().getViewMetrics(true);
              created.moveTo(
                new Blockly.utils.Coordinate(m.left + m.width * 0.5, m.top + m.height * 0.28),
              );
              created.bumpNeighbours();
              created.select();
            } catch {
              /* block disposed meanwhile */
            }
          });
          return created;
        };
      }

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
  return <div ref={hostRef} className="workspace-host" aria-label="Block workspace" />;
}
