/**
 * Creating Eidovel blocks from the palette search results.
 *
 * The palette itself is Blockly's native toolbox + flyout (drag or click a
 * rendered block there). This helper handles the search-result path: create the
 * block, attach sensible numeric shadows so it is usable immediately, and place
 * it in the middle of the visible workspace.
 */
import * as Blockly from 'blockly';
import { WORKSHOP_CATEGORIES, workshopShadow } from './workshopBlocks';
import { OBJECTIVE_CATEGORY, objectiveShadow } from './objectiveBlocks';
import { MATH_LAYER_CATEGORY, mathLayerShadow } from './mathLayerBlocks';
import { advancedShadow } from './advancedBlocks';
import { MANUAL_CATEGORIES, manualShadow } from './manualBlocks';
import { visualShadow } from './visualBlocks';
import { newModuleBlock } from './moduleBlocks';
import { newComponentBlock } from './componentBlocks';
import { imageShadow } from './imageBlocks';
import { composerShadow, GRAPH_CATEGORY, FIT_CATEGORY, INSPECT_CATEGORY } from './composerBlocks';
import { isTableBlock, isTensorOp, isAdvancedBlock, isImageBlock, isVisualBlock } from '@eidovel/core';
import { tensorShadow } from './tensorBlocks';
import { tableShadow } from './tableBlocks';
import { fileShadow, FILE_CATEGORY } from './fileBlocks';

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

type BlockState = Blockly.serialization.blocks.State;

function shadow(type: string, name: string, checks: string[] | null): BlockState | undefined {
  if (MANUAL_CATEGORIES.some(c => c.blocks.includes(type))) return manualShadow(type, name);
  if (MATH_LAYER_CATEGORY.blocks.includes(type)) return mathLayerShadow(type, name);
  if (OBJECTIVE_CATEGORY.blocks.includes(type)) return objectiveShadow(type, name);
  if (WORKSHOP_CATEGORIES.some(c => c.blocks.includes(type))) return workshopShadow(type, name);
  if (isAdvancedBlock(type) || ['eidovel_pad_sequences', 'eidovel_sequence_lengths', 'eidovel_sequence_mask'].includes(type)) {
    return advancedShadow(type, name);
  }
  if (isVisualBlock(type)) return visualShadow(type, name);
  if (isImageBlock(type)) return imageShadow(type, name);
  if (type === 'eidovel_three_way' || [GRAPH_CATEGORY, FIT_CATEGORY, INSPECT_CATEGORY].some(c => c.blocks.includes(type))) {
    return composerShadow(type, name);
  }
  if (isTensorOp(type)) return tensorShadow(type, name);
  if (isTableBlock(type)) return tableShadow(type, name);
  if (FILE_CATEGORY.blocks.includes(type)) return fileShadow(type, name);
  const num = (NUM: number) => ({ type: 'math_number', fields: { NUM } });
  const str = (TEXT: string) => ({ type: 'text', fields: { TEXT } });
  if(type==='eidovel_ml_fit' && name==='MODEL')return {type:'eidovel_ml_forest'};
  if(type==='eidovel_ml_fit' && name==='PREP')return {type:'eidovel_ml_prepare'};
  if (name === 'PROMPT') return str('Enter a value');
  if (type === 'eidovel_show') return str('Hello!');
  if (type === 'eidovel_change') return num(1);
  if (type === 'text_join' || name === 'TEXT') return str('text');
  if (name === 'KEY') return str('key');
  if (/^KEY\d+$/.test(name)) return str('key' + (Number(name.slice(3)) + 1));
  if (/^VALUE\d+$/.test(name)) return num(0);
  if (name === 'SEP') return str(' ');
  if (name === 'FIND') return str('a');
  if (name === 'WITH') return str('b');
  if (name === 'STEP' || name === 'START') return num(1);
  if (name === 'END') return num(3);
  if (type === 'eidovel_for' && name === 'FROM') return num(1);
  if (type === 'eidovel_compile_network') {
    if (name === 'LOSS') return { type: 'eidovel_loss_crossentropy' };
    if (name === 'OPTIMIZER') return { type: 'eidovel_optimizer_adam', inputs: { LR: { shadow: num(0.01) } } };
  }
  if (type === 'eidovel_sequential') {
    if (name === 'LAYER1') return { type: 'eidovel_relu' };
    return { type: 'eidovel_linear', inputs: { UNITS: { shadow: num(name === 'LAYER0' ? 8 : 2) } } };
  }
  if (checks?.includes('Boolean')) return { type: 'logic_boolean', fields: { BOOL: 'TRUE' } };
  if (checks?.includes('String')) return str('text');
  if (checks && !checks.includes('Number')) return;
  if (name === 'VALUE' && type === 'eidovel_shape') return;
  if (name in DEFAULT_NUMBERS) return num(DEFAULT_NUMBERS[name]);
  if (checks?.includes('Number')) return num(1);
}

// The flyout and search use identical serialised defaults. Do not copy field
// variable IDs from a preview workspace into the user's project.
const templates = new Map<string, BlockState>();
export function paletteBlock(type: string): BlockState {
  const component = newModuleBlock(type) ?? newComponentBlock(type);
  if (component) return component;
  const cached = templates.get(type);
  if (cached) return structuredClone(cached);
  const workspace = new Blockly.Workspace();
  Blockly.Events.disable();
  try {
    const block = workspace.newBlock(type);
    const inputs: NonNullable<BlockState['inputs']> = {};
    for (const input of block.inputList) {
      if (input.type !== Blockly.inputs.inputTypes.VALUE || !input.connection) continue;
      const child = shadow(type, input.name, input.connection.getCheck());
      if (child) inputs[input.name] = { shadow: child };
    }
    const state: BlockState = { type, inputs };
    if (['eidovel_train', 'eidovel_resume', 'eidovel_compile_network', 'eidovel_predict', 'eidovel_show_probs',
      'eidovel_accuracy', 'eidovel_confusion', 'eidovel_loss'].includes(type)) state.inline = false;
    templates.set(type, state);
    return structuredClone(state);
  } finally {
    workspace.dispose();
    Blockly.Events.enable();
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
  state?: BlockState,
): string | null {
  try {
    Blockly.Events.setGroup(true);
    const svg = Blockly.serialization.blocks.append(state ?? newModuleBlock(type, workspace) ?? newComponentBlock(type, workspace) ?? paletteBlock(type), workspace, { recordUndo: true }) as Blockly.BlockSvg;
    const block = svg;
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
