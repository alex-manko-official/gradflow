import * as Blockly from 'blockly';
import type { CategoryDef } from './blocks';

type State = Blockly.serialization.blocks.State;
const colour = '#70508E';
const initial = 'Residual';
const definition = 'gradflow_module_define';
const call = 'gradflow_module_call';
const repeat = 'gradflow_module_repeat';
const scan = 'gradflow_module_scan';
const width = 'gradflow_module_width';
const setting = 'gradflow_module_setting';
const port = 'gradflow_module_port';
const output = 'gradflow_module_output';
const uses = [call, repeat, scan];
const connections = ['Node', 'Array'];

export const MODULE_CATEGORY: CategoryDef = {
  id: 'modules', label: 'Modules', hint: 'Reusable branches, shared weights and recurrent cells',
  colour, blocks: [definition, call, port, output, width, setting, repeat, scan],
};

export function moduleDefs(ws: Blockly.Workspace) {
  return ws.getTopBlocks(true).filter(b => b.type === definition);
}

const nameOf = (b: Blockly.Block) => String(b.getFieldValue('NAME')).trim();

export function nextModuleName(ws: Blockly.Workspace) {
  const names = moduleDefs(ws).map(nameOf);
  let name = initial, i = 1;
  while (names.includes(name)) name = initial + ' ' + ++i;
  return name;
}

const num = (NUM: number) => ({ shadow: { type: 'math_number', fields: { NUM } } });

export function moduleCallState(name: string, units: number, type = call): State {
  return {
    type, fields: { NAME: name, WEIGHTS: 'own' },
    inputs: { WIDTH: num(units), ...(type === repeat ? { TIMES: num(2) } : {}) },
  };
}

export function newModuleBlock(type: string, ws?: Blockly.Workspace): State | undefined {
  if (type === setting) return { type, inputs: { DEFAULT: num(8) } };
  if (uses.includes(type)) {
    const defs = ws ? moduleDefs(ws) : [];
    const match = type === scan ? defs.find(d => Number(d.getFieldValue('INPUTS')) > 1) : defs[0];
    const def = match ?? defs[0];
    return moduleCallState(def ? nameOf(def) : initial, def ? Number(def.getFieldValue('DEFAULT_WIDTH')) : 8, type);
  }
  if (type === definition) {
    const input = () => ({ block: { type: port, fields: { INDEX: 1 } } });
    return {
      type, fields: { NAME: ws ? nextModuleName(ws) : initial, DEFAULT_WIDTH: 0 },
      inputs: { RESULT: { block: {
        type: 'gradflow_graph_merge', fields: { OP: 'add' }, inputs: {
          A: input(),
          B: { block: {
            type: 'gradflow_graph_apply',
            inputs: {
              SOURCE: input(),
              LAYER: { block: { type: 'gradflow_linear', inputs: { UNITS: { block: { type: width } } } } },
            },
          } },
        },
      } } },
    };
  }
  if (MODULE_CATEGORY.blocks.includes(type)) return { type };
}

export function reusableModules(ws: Blockly.Workspace) {
  const defs = moduleDefs(ws);
  const states = defs.map(d => moduleCallState(nameOf(d), Number(d.getFieldValue('DEFAULT_WIDTH'))));
  for (const type of MODULE_CATEGORY.blocks) {
    if (type !== call || !defs.length) states.push(newModuleBlock(type, ws)!);
  }
  return states.map(state => ({ kind: 'block', ...state }));
}

/** Permit restoring a reference before its definition or in a flyout workspace. */
class ModuleName extends Blockly.FieldDropdown {
  private requested?: string;
  constructor() {
    super(function () {
      const current = (this as ModuleName).requested ?? this.getValue();
      const ws = this.getSourceBlock()?.workspace;
      const names = new Set(ws ? moduleDefs(ws).map(nameOf).filter(Boolean) : []);
      if (current) names.add(current);
      if (!names.size) names.add(initial);
      return Array.from(names, n => [n, n] as [string, string]);
    });
  }

  protected override doClassValidation_(value?: string) {
    if (!value?.trim()) return null;
    this.requested = value.trim();
    this.getOptions(false);
    return this.requested;
  }
}

const nameField = (initial: string) => new Blockly.FieldTextInput(initial);
const indexField = () => new Blockly.FieldNumber(1, 1, 64, 1);
const labels = (block: Blockly.Block) => {
  const list = (field: string) => String(block.getFieldValue(field) ?? '').trim();
  const inputs = Number(list('INPUTS')), outputs = Number(list('OUTPUTS'));
  const names = (field: string, count: number) => {
    const parts = list(field).split(',');
    return Array.from({ length: count }, (_, i) => (i + 1) + ' ' + (parts[i]?.trim() || '')).join(' · ');
  };
  return [list('DESCRIPTION'), 'Inputs ' + names('LABELS', inputs), 'Outputs ' + names('RETURNS', outputs)].filter(Boolean).join('\n');
};

export function defineModuleBlocks() {
  if (Blockly.Blocks[definition]) return;
  Blockly.Blocks[definition] = {
    init(this: Blockly.Block) {
      this.appendDummyInput().appendField('define module')
        .appendField(new Blockly.FieldTextInput(initial, s => s.trim() || null), 'NAME');
      this.appendDummyInput().appendField('inputs').appendField(indexField(), 'INPUTS')
        .appendField('names').appendField(nameField('x'), 'LABELS');
      this.appendDummyInput().appendField('outputs').appendField(indexField(), 'OUTPUTS')
        .appendField('names').appendField(nameField('y'), 'RETURNS');
      this.appendDummyInput().appendField('default width').appendField(new Blockly.FieldNumber(8, 0, 4096, 1), 'DEFAULT_WIDTH')
        .appendField('· 0 auto');
      this.appendDummyInput().appendField('about').appendField(nameField(''), 'DESCRIPTION');
      this.appendStatementInput('BODY').appendField('local values');
      this.appendValueInput('RESULT').setCheck(connections).appendField('return');
      this.setInputsInline(false);
      this.setColour(colour);
      this.setTooltip('Name the ports in order, separated by commas. Use module inputs, local Set blocks and applied layers. Return a pair or list for multiple outputs.');
    },
  };
  for (const type of uses) Blockly.Blocks[type] = {
    init(this: Blockly.Block) {
      this.appendDummyInput().appendField(type === scan ? 'scan cell' : type === repeat ? 'repeat module' : 'use module')
        .appendField<string>(new ModuleName(), 'NAME');
      this.appendValueInput('SOURCE').setCheck(type === scan ? 'Node' : connections)
        .appendField(type === scan ? 'sequence' : 'inputs');
      if (type === repeat) this.appendValueInput('TIMES').setCheck('Number').appendField('times');
      this.appendValueInput('WIDTH').setCheck('Number').appendField('width · 0 auto');
      this.appendValueInput('SETTINGS').setCheck('Dictionary').appendField('settings · optional');
      if (type === scan) {
        this.appendValueInput('STATE').setCheck(connections).appendField('initial state · optional');
        this.appendValueInput('MASK').setCheck('Node').appendField('keep mask · optional');
        this.appendDummyInput().appendField('return').appendField(new Blockly.FieldDropdown([
          ['last output', 'last'], ['sequence', 'sequence'], ['sequence + final states', 'all'],
        ]), 'RETURN');
        this.appendDummyInput().appendField('detach between steps').appendField(new Blockly.FieldCheckbox('FALSE'), 'DETACH');
      }
      this.appendDummyInput().appendField(new Blockly.FieldDropdown([
        [type === scan ? 'share across steps' : 'separate weights', 'own'],
        [type === scan ? 'share across scans' : 'shared weights', 'shared'],
      ]), 'WEIGHTS');
      this.setColour(colour);
      this.setOutput(true, connections);
      this.setInputsInline(false);
      this.setTooltip(() => {
        const def = moduleDefs(this.workspace).find(d => nameOf(d) === nameOf(this));
        const tip = type === scan
          ? 'The same cell runs at every time step. Use [step, state] → state or [step, h, …] → [output, next h, …]. Empty states start at zero. Mask zeros preserve state.'
          : type === repeat ? 'Feed each result back into the same module. Choose shared weights to tie all copies.'
          : 'Use a pair or list for multiple inputs. Shared calls reuse weights in one model. Width 0 follows the first input.';
        const help = tip + ' Supply named numbers in a dictionary to override module settings.';
        return def ? labels(def) + '\n' + help : help;
      });
    },
  };
  for (const type of [port, output]) Blockly.Blocks[type] = {
    init(this: Blockly.Block) {
      this.appendDummyInput().appendField(type === output ? 'module output' : 'module input').appendField(indexField(), 'INDEX');
      if (type === output) this.appendValueInput('SOURCE').setCheck(connections).appendField('of');
      this.setOutput(true, 'Node');
      this.setInputsInline(true);
      this.setColour(colour);
      this.setTooltip(type === output ? 'Choose an output or final state by number, starting at 1. Save the module result first to reuse it.'
        : 'Inside a definition, read one incoming connection by number. Inputs start at 1.');
    },
  };
  Blockly.Blocks[width] = {
    init(this: Blockly.Block) {
      this.appendDummyInput().appendField('module width');
      this.setOutput(true, 'Number');
      this.setColour(colour);
      this.setTooltip('The width supplied by this call. Place it in a number socket inside a module definition.');
    },
  };
  Blockly.Blocks[setting] = {
    init(this: Blockly.Block) {
      this.appendDummyInput().appendField('module setting')
        .appendField(new Blockly.FieldTextInput('units', value => value.trim() || null), 'KEY');
      this.appendValueInput('DEFAULT').setCheck('Number').appendField('default');
      this.setInputsInline(true);
      this.setOutput(true, 'Number');
      this.setColour(colour);
      this.setTooltip('Inside a definition, read a number from the settings dictionary on this module call. Use the same key in both places.');
    },
  };
}

export function moduleMenu(ws: Blockly.WorkspaceSvg) {
  const registry = Blockly.ContextMenuRegistry.registry;
  const id = 'gf_use_module_' + ws.id;
  registry.register({
    scopeType: Blockly.ContextMenuRegistry.ScopeType.BLOCK, id, weight: 2, displayText: 'Use this module',
    preconditionFn: ({ block }) => block?.workspace === ws && block.type === definition ? 'enabled' : 'hidden',
    callback: ({ block }) => {
      if (!block) return;
      const { x, y } = block.getRelativeToSurfaceXY();
      const state = moduleCallState(nameOf(block), Number(block.getFieldValue('DEFAULT_WIDTH')));
      const created = Blockly.serialization.blocks.append({ ...state, x: x + block.width + 36, y }, ws, { recordUndo: true });
      (created as Blockly.BlockSvg).select();
    },
  });
  const rename = (event: Blockly.Events.Abstract) => {
    if (event.type !== Blockly.Events.BLOCK_CHANGE || !event.recordUndo) return;
    const change = event as Blockly.Events.BlockChange;
    if (change.element !== 'field' || change.name !== 'NAME' || !change.blockId) return;
    if (ws.getBlockById(change.blockId)?.type !== definition) return;
    const from = String(change.oldValue).trim(), to = String(change.newValue).trim();
    if (!from || !to || from === to || moduleDefs(ws).some(d => d.id !== change.blockId && [from, to].includes(nameOf(d)))) return;
    const group = Blockly.Events.getGroup();
    Blockly.Events.setGroup(change.group || true);
    try {
      for (const use of ws.getAllBlocks(false)) {
        if (uses.includes(use.type) && nameOf(use) === from) use.setFieldValue(to, 'NAME');
      }
    } finally {
      Blockly.Events.setGroup(group);
    }
  };
  ws.addChangeListener(rename);
  return () => {
    registry.unregister(id);
    ws.removeChangeListener(rename);
  };
}
