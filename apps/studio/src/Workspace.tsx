import { useEffect, useRef, useState } from 'react';
import { upgradeStudy, type WorkspaceState } from '@eidovel/core';
import * as Blockly from 'blockly';
import { defineEidovelBlocks } from './blocks';
import { PersonalBlocks, registerShelf } from './PersonalBlocks';
import { buildPaletteToolbox, registerProjectToolbox } from './toolbox';
import { defineTheme } from './theme';
import { moduleMenu } from './moduleBlocks';
import { branchMenu, type ModuleBranchRequest } from './moduleBranch';
import { componentMenu } from './componentBlocks';
import ComponentDialog from './ComponentDialog';

/** Preview scale for the palette flyout: readable cards, independent of workspace zoom. */
const FLYOUT_PREVIEW_SCALE = 0.9;

// Older projects could put the start event after another command or inside
// a loop. Keep both stacks and everything below the event when reopening them.
function separateStartBlocks(raw: unknown) {
  type BlockState = Blockly.serialization.blocks.State;
  const state = raw as { blocks?: { blocks?: BlockState[] } };
  const roots = state?.blocks?.blocks;
  if (!Array.isArray(roots)) return state;

  const pending = roots.slice();
  const misplaced: Blockly.serialization.blocks.ConnectionState[] = [];
  while (pending.length) {
    const block = pending.pop()!;
    for (const edge of [block.next, ...Object.values(block.inputs ?? {})]) {
      if (!edge?.block) continue;
      pending.push(edge.block);
      if (edge.block.type === 'eidovel_when_clicked') misplaced.push(edge);
    }
  }
  if (!misplaced.length) return state;

  // Clone the graph once so the edges refer to the copied blocks, leaving
  // the original project and any undo snapshot untouched.
  const copy = structuredClone({roots, misplaced});
  const right = roots.reduce((max, root) => Math.max(max, root.x ?? 0), 0);
  copy.misplaced.forEach((edge, i) => {
    copy.roots.push({...edge.block!, x: right + (i + 1) * 400, y: 40});
    delete edge.block;
  });
  return {...state, blocks: {...state.blocks, blocks: copy.roots}};
}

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
  onModuleBranch: (request: ModuleBranchRequest) => void;
}

let blocksDefined = false;

export default function Workspace({ onWorkspaceReady, onHandle, onChanged, onModuleBranch }: Props) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const wsRef = useRef<Blockly.WorkspaceSvg | null>(null);
  const [saving,shelf]=useState<Blockly.Block|null>();
  const [error, setError] = useState<string | null>(null);
  const [componentSource, setComponentSource] = useState<Blockly.BlockSvg | null>(null);
  const callbacksRef = useRef({ onWorkspaceReady, onHandle, onChanged, onModuleBranch });
  callbacksRef.current = { onWorkspaceReady, onHandle, onChanged, onModuleBranch };

  useEffect(() => {
    if (!hostRef.current) return;
    // React StrictMode mounts effects twice in development: block definitions
    // live in a module-level registry, so define them exactly once.
    if (!blocksDefined) {
      defineEidovelBlocks();
      blocksDefined = true;
    }
    const theme = defineTheme();
    const toolbox = buildPaletteToolbox();

    try {
      const ws = Blockly.inject(hostRef.current, {
        renderer: 'zelos',
        // Trim vertical padding while keeping the text and connection geometry legible.
        rendererOverrides: {
          MIN_BLOCK_HEIGHT: 40,
          FIELD_BORDER_RECT_HEIGHT: 28,
          FIELD_BORDER_RECT_Y_PADDING: 4.5,
          FIELD_DROPDOWN_BORDER_RECT_HEIGHT: 28,
          DUMMY_INPUT_MIN_HEIGHT: 28,
          EMPTY_INLINE_INPUT_HEIGHT: 28,
          MEDIUM_PADDING: 6,
        },
        theme,
        trashcan: true,
        sounds: false,
        maxTrashcanContents: 10,
        zoom: {
          controls: false,
          wheel: true,
          startScale: 0.9,
          maxScale: 2,
          minScale: 0.4,
          scaleSpeed: 1.1,
        },
        move: { scrollbars: true, drag: true, wheel: true },
        grid: { spacing: 24, length: 2, colour: '#C3CDDF', snap: false },
        toolbox,
        media: './blockly-media/',
      });
      wsRef.current = ws;
      registerProjectToolbox(ws);
      const unregisterShelf=registerShelf(ws,block=>shelf(block??null));
      const unregisterModules = moduleMenu(ws);
      const unregisterBranch = branchMenu(ws, request => callbacksRef.current.onModuleBranch(request));
      const unregisterComponents = componentMenu(ws, setComponentSource);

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
        scaleable.getFlyoutScale = () => matchMedia('(max-width: 680px)').matches ? .77 : FLYOUT_PREVIEW_SCALE;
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
        for (const b of ws.getAllBlocks(false)) b.setWarningText(null, 'eidovel');
      };

      const handle: WorkspaceHandle = {
        workspace: ws,
        save: () => Blockly.serialization.workspaces.save(ws),
        load: (state) => {
          const previous = Blockly.serialization.workspaces.save(ws);
          Blockly.Events.disable();
          try {
            ws.clear();
            Blockly.serialization.workspaces.load(separateStartBlocks(upgradeStudy(state as WorkspaceState)), ws, { recordUndo: false });
          } catch (e) {
            // A malformed or newer import must not replace the current project.
            ws.clear();
            Blockly.serialization.workspaces.load(previous, ws, { recordUndo: false });
            throw e;
          } finally {
            Blockly.Events.enable();
          }
          ws.clearUndo();
          ws.getToolbox()?.clearSelection();
          // Show short programs in full. Keep tall stacks at a legible scale and
          // open on their first statement, with room for shape annotations.
          const stacks = ws.getTopBlocks(false);
          const start = stacks.find(b => b.type === 'eidovel_when_clicked');
          if (start && stacks.length === 1) {
            const view = ws.getMetricsManager().getViewMetrics();
            const bounds = start.getBoundingRectangle();
            const width = Math.max(1, bounds.right - bounds.left);
            const height = Math.max(1, bounds.bottom - bounds.top);
            const scale = Math.max(.76, Math.min(1, (view.width - 42) / width, (view.height - 56) / height));
            ws.setScale(scale);
            const left = Math.max(16, (view.width - width * scale - 42) / 2);
            ws.scroll(left - bounds.left * scale, 26 - bounds.top * scale);
          } else {
            ws.zoomToFit();
            if (start && ws.scale < .76) {
              const bounds = start.getBoundingRectangle();
              ws.setScale(.76);
              ws.scroll(24 - bounds.left * ws.scale, 24 - bounds.top * ws.scale);
            } else if (ws.scale > 1) {
              ws.setScale(1);
              ws.scrollCenter();
            }
          }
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
            block.setWarningText('Error. See Terminal', 'eidovel');
            ws.centerOnBlock(blockId, true);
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
        const definition = ev instanceof Blockly.Events.BlockChange && ev.blockId ? ws.getBlockById(ev.blockId)?.type : undefined;
        if (ev instanceof Blockly.Events.BlockChange && ev.element === 'field' &&
            ev.name === 'NAME' && (definition === 'eidovel_define' || definition === 'eidovel_component_define')) {
          const before = String(ev.oldValue ?? '').trim();
          const after = String(ev.newValue ?? '').trim();
          const hasOther = ws.getTopBlocks(false).some(b => b.type === definition &&
            b.id !== ev.blockId && [before, after].includes(String(b.getFieldValue('NAME')).trim()));
          if (before && after && before !== after && !hasOther) {
            // The definition owns its name. Keep bound calls together on rename.
            const group = Blockly.Events.getGroup();
            Blockly.Events.setGroup(ev.group);
            try {
              for (const b of ws.getAllBlocks(false)) {
                const matches = definition === 'eidovel_component_define' ? b.type === 'eidovel_component'
                  : b.type === 'eidovel_call' || b.type === 'eidovel_call_stmt';
                if (matches &&
                    String(b.getFieldValue('NAME')).trim() === before) b.setFieldValue(after, 'NAME');
              }
            } finally {
              Blockly.Events.setGroup(group);
            }
          }
        }
        callbacksRef.current.onChanged();
      };
      ws.addChangeListener(onChange);

      return () => {
        unregisterShelf();
        unregisterComponents();
        unregisterModules();
        unregisterBranch();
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
  return <>
    <div ref={hostRef} className="workspace-host" aria-label="Block workspace" />
    {saving!==undefined&&<PersonalBlocks source={saving} close={()=>{shelf(undefined);wsRef.current?.getToolbox()?.refreshSelection();}}/>}
    {componentSource && <ComponentDialog source={componentSource} close={() => setComponentSource(null)} />}
  </>;
}
