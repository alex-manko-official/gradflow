/**
 * Blockly toolbox definition for the palette.
 *
 * Gradflow's left sidebar is Blockly's own category toolbox: category rows
 * plus a flyout that shows real, rendered Blockly blocks (same renderer, same
 * colours, same fields as the blocks dragged onto the workspace). We only
 * supply the data: one category per palette group, each holding block
 * definitions serialized from the real blocks so every default value (shadow
 * inputs like `units 8` or `epochs 50`) is visible in the preview before the
 * block is added.
 */
import * as Blockly from 'blockly';
import { CATEGORIES, type CategoryDef } from './blocks';
import { DEFAULT_NUMBERS as SHADOW_NUMBERS } from './spawn';

export interface ToolboxBlock {
  kind: 'block';
  type: string;
  /** Serialized block state with default shadow inputs attached (no id). */
  inputs?: Record<string, unknown>;
  fields?: Record<string, unknown>;
  extraState?: unknown;
}

export interface PaletteToolbox {
  kind: 'categoryToolbox';
  contents: PaletteCategory[];
}

export interface PaletteCategory {
  kind: 'category';
  id: string;
  name: string;
  colour: string;
  tooltip: string;
  /** Custom icon class so the category row gets a coloured dot in our palette CSS. */
  cssconfig: { icon: string };
  contents: ToolboxBlock[];
}

/** Blocks that look better stacked in the narrow flyout preview. */
const STACKED_PREVIEWS = new Set([
  'gradflow_compile',
  'gradflow_train',
  'gradflow_dense',
  'gradflow_split',
  'gradflow_accuracy',
  'gradflow_loss',
  'gradflow_confusion',
  'gradflow_predict',
  'gradflow_show_probs',
  'math_random_int',
  'math_single',
  'math_modulo',
  'text_join',
  'gradflow_slice',
  'gradflow_list_item',
  'gradflow_noise',
]);

/** Blockly saves ids on blocks and on shadow inputs; the flyout recreates them. */
function stripIds(state: unknown): void {
  if (!state || typeof state !== 'object') return;
  const rec = state as Record<string, unknown>;
  delete rec.id;
  if (rec.inputs && typeof rec.inputs === 'object') {
    for (const conn of Object.values(rec.inputs as Record<string, unknown>)) {
      const connRec = conn as Record<string, unknown>;
      if (connRec.shadow) stripIds(connRec.shadow);
      if (connRec.block) stripIds(connRec.block);
    }
  }
  if (rec.next && typeof rec.next === 'object') stripIds((rec.next as Record<string, unknown>).block);
}

let serializingWorkspace: Blockly.WorkspaceSvg | null = null;

/**
 * Serialize the palette preview for one block type: a real Blockly block with
 * its default shadow inputs (numbers, text chunks, a default dataset / model /
 * tensor slot where it makes the preview complete).
 */
function serializePaletteBlock(type: string): ToolboxBlock {
  const script = document.createElement('div');
  script.style.cssText = 'position:fixed;left:-4000px;top:0;width:800px;height:600px;pointer-events:none;';
  document.body.appendChild(script);
  try {
    serializingWorkspace = Blockly.inject(script, {
      renderer: 'zelos',
      sounds: false,
      readOnly: true,
      zoom: { controls: false, wheel: false },
    });
    const ws = serializingWorkspace;
    const block = ws.newBlock(type);

    // Attach shadow inputs where the block has an empty number/text slot.
    // Only the numbers the real spawn path would fill in (same rule as
    // spawn.ts: unchecked number slots); checked slots stay as sockets, which
    // also keeps the preview honest — you still see what plugs in where.
    for (const input of block.inputList) {
      if (input.type !== Blockly.inputs.inputTypes.VALUE) continue;
      if (input.connection?.targetConnection) continue;
      const conn = input.connection;
      if (!conn) continue;

      const name = input.name;
      if (type === 'text_join' && (name === 'ADD0' || name === 'ADD1')) {
        const sh = ws.newBlock('text');
        sh.setShadow(true);
        (sh as Blockly.BlockSvg).initSvg();
        sh.setFieldValue('text', 'TEXT');
        (sh as Blockly.BlockSvg).render();
        conn.connect(sh.outputConnection!);
        continue;
      }
      if (name in SHADOW_NUMBERS) {
        const sh = ws.newBlock('math_number');
        sh.setShadow(true);
        (sh as Blockly.BlockSvg).initSvg();
        sh.setFieldValue(SHADOW_NUMBERS[name], 'NUM');
        (sh as Blockly.BlockSvg).render();
        conn.connect(sh.outputConnection!);
      }
    }

    if (STACKED_PREVIEWS.has(type)) block.setInputsInline(false);

    (block as Blockly.BlockSvg).initSvg();
    (block as Blockly.BlockSvg).render();

    const state = Blockly.serialization.blocks.save(block) as unknown as Record<string, unknown>;
    (block as Blockly.BlockSvg).dispose(false);
    stripIds(state);
    return { kind: 'block', ...(state as { type: string }) };
  } finally {
    serializingWorkspace?.dispose();
    serializingWorkspace = null;
    script.remove();
  }
}

let cachedToolbox: PaletteToolbox | null = null;

/** Cache key so a hot reload / category edit rebuilds the toolbox. */
let cacheKey = '';

function keyFor(cats: CategoryDef[]): string {
  return cats.map((c) => `${c.id}:${c.blocks.join(',')}`).join('|');
}

/** Build (and cache) the Blockly category toolbox definition. */
export function buildPaletteToolbox(categories: CategoryDef[] = CATEGORIES): PaletteToolbox {
  const key = keyFor(categories);
  if (cachedToolbox && cacheKey === key) return cachedToolbox;
  const contents: PaletteCategory[] = categories.map((cat) => ({
    kind: 'category',
    id: cat.id,
    name: cat.label,
    colour: cat.colour,
    tooltip: cat.hint,
    cssconfig: { icon: `gf-cat-dot gf-cat-${cat.id}` },
    contents: cat.blocks.map((type) => serializePaletteBlock(type)),
  }));
  cachedToolbox = { kind: 'categoryToolbox', contents };
  cacheKey = key;
  return cachedToolbox;
}
