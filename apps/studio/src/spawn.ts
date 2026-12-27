/**
 * Creating Gradflow blocks from the palette search results.
 *
 * The palette itself is Blockly's native toolbox + flyout (drag or click a
 * rendered block there). This helper handles the search-result path: create the
 * block, attach sensible numeric shadows so it is usable immediately, and place
 * it in the middle of the visible workspace.
 */
import * as Blockly from 'blockly';

/** Sensible default numbers for empty number slots when a block is added from the palette. */
export const DEFAULT_NUMBERS: Record<string, number> = {
  UNITS: 8,
  LR: 0.01,
  PERCENT: 20,
  RATE: 0.2,
  EPOCHS: 50,
  BATCH: 16,
  SECONDS: 1,
  TIMES: 3,
  INDEX: 1,
  FROM: 0,
  TO: 5,
  AMOUNT: 0.1,
  A: 0,
  B: 0,
  DELTA: 1,
  DIVIDEND: 0,
  DIVISOR: 1,
  NUM: 0,
  NUMBER_TO_CHECK: 0,
  LOW: 0,
  HIGH: 1,
  VALUE: 0,
};

function attachDefaultShadows(block: Blockly.Block, workspace: Blockly.WorkspaceSvg): void {
  for (const input of block.inputList) {
    if (input.type !== Blockly.inputs.inputTypes.VALUE) continue;
    if (input.connection?.targetConnection) continue;
    const name = input.name;
    const conn = input.connection;
    if (!conn) continue;
    // text_join: add two default text chunks so the block is usable immediately.
    if (block.type === 'text_join') {
      if (name === 'ADD0' || name === 'ADD1') {
        const shadow = workspace.newBlock('text');
        shadow.setShadow(true);
        (shadow as Blockly.BlockSvg).initSvg();
        conn.connect(shadow.outputConnection!);
      }
      continue;
    }
    if (name in DEFAULT_NUMBERS) {
      const shadow = workspace.newBlock('math_number');
      shadow.setShadow(true);
      (shadow as Blockly.BlockSvg).initSvg();
      shadow.setFieldValue(DEFAULT_NUMBERS[name], 'NUM');
      shadow.render();
      conn.connect(shadow.outputConnection!);
    }
  }
}

export interface SpawnPoint {
  /** Viewport coordinates of the pointer (for drag-and-drop). */
  clientX: number;
  clientY: number;
}

/** Create a block of `type` on the workspace and select it. Returns its id. */
export function spawnBlock(
  workspace: Blockly.WorkspaceSvg,
  type: string,
  at?: SpawnPoint,
): string | null {
  try {
    Blockly.Events.setGroup(true);
    const block = workspace.newBlock(type);
    attachDefaultShadows(block, workspace);
    const svg = block as Blockly.BlockSvg;
    svg.initSvg();
    svg.render();

    let x: number;
    let y: number;
    if (at) {
      const wsPoint = Blockly.utils.svgMath.screenToWsCoordinates(
        workspace,
        new Blockly.utils.Coordinate(at.clientX, at.clientY),
      );
      // centre the new block's top-left roughly under the cursor
      const size = svg.getHeightWidth?.() ?? { width: 120, height: 30 };
      x = wsPoint.x - size.width / 2;
      y = wsPoint.y - size.height / 2;
      block.moveBy(x, y);
    } else {
      const metrics = workspace.getMetricsManager().getViewMetrics(true);
      // Drop the block into the visible part of the workspace, slightly random
      // so repeated clicks do not pile up in one spot. No view scrolling.
      x = metrics.left + metrics.width * 0.5 + Math.random() * 60;
      y = metrics.top + metrics.height * 0.25 + Math.random() * 60;
      block.moveBy(x, y);
    }
    block.select();
    Blockly.Events.setGroup(false);
    return block.id;
  } catch (e) {
    Blockly.Events.setGroup(false);
    console.error('spawn failed', type, e);
    return null;
  }
}
