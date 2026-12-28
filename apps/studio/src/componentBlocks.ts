import * as Blockly from 'blockly';
import type { CategoryDef } from './blocks';

type State = Blockly.serialization.blocks.State;
const colour = '#755391';
const initialName = 'Feature block';
const definition = 'gradflow_component_define';
const instance = 'gradflow_component';
const width = 'gradflow_component_width';

export const COMPONENT_CATEGORY: CategoryDef = {
  id: 'components', label: 'Components', hint: 'Reusable groups of layers and shared weights',
  colour, blocks: [definition, instance, width],
};

export function componentDefs(ws: Blockly.Workspace) {
  return ws.getTopBlocks(true).filter(b => b.type === definition);
}
const nameOf = (b: Blockly.Block) => String(b.getFieldValue('NAME')).trim();

export function nextComponentName(ws: Blockly.Workspace): string {
  const names = componentDefs(ws).map(nameOf);
  let name = initialName, i = 1;
  while (names.includes(name)) name = initialName + ' ' + ++i;
  return name;
}

export function instanceState(name = initialName, units = 8): State {
  return {
    type: instance, fields: { NAME: name, WEIGHTS: 'own' },
    inputs: { WIDTH: { shadow: { type: 'math_number', fields: { NUM: units } } } },
  };
}

export function definitionState(name = initialName): State {
  return {
    type: definition, fields: { NAME: name, COUNT: 2, DEFAULT_WIDTH: 8 }, extraState: { count: 2 },
    inputs: {
      LAYER0: { block: { type: 'gradflow_linear', inputs: { UNITS: { block: { type: width } } } } },
      LAYER1: { block: { type: 'gradflow_relu' } },
    },
  };
}

export function newComponentBlock(type: string, ws?: Blockly.Workspace): State | undefined {
  if (type === definition) return definitionState(ws ? nextComponentName(ws) : initialName);
  if (type === instance) {
    const first = ws && componentDefs(ws)[0];
    return first ? instanceState(nameOf(first), Number(first.getFieldValue('DEFAULT_WIDTH'))) : instanceState();
  }
}

/** References can load before their definitions, including in the flyout workspace. */
class ComponentName extends Blockly.FieldDropdown {
  private requested?: string;
  constructor() {
    super(function () {
      const current = (this as ComponentName).requested ?? this.getValue();
      const ws = this.getSourceBlock()?.workspace;
      const names = new Set(ws ? componentDefs(ws).map(nameOf).filter(Boolean) : []);
      if (current) names.add(current);
      if (!names.size) names.add(initialName);
      return Array.from(names, n => [n, n] as [string, string]);
    });
  }

  protected override doClassValidation_(value?: string): string | null {
    if (!value?.trim()) return null;
    this.requested = value.trim();
    this.getOptions(false);
    return this.requested;
  }
}

export function defineComponentBlocks(): void {
  if (Blockly.Blocks[definition]) return;
  Blockly.Blocks[definition] = {
    init(this: Blockly.Block) {
      let size = 0;
      const count = new Blockly.FieldNumber(2, 1, 64, 1);
      const resize = (n: number) => {
        while (size > n) this.removeInput('LAYER' + --size);
        while (size < n) this.appendValueInput('LAYER' + size).setCheck('Layer').appendField(String(++size));
      };
      this.appendDummyInput().appendField('component').appendField(new Blockly.FieldTextInput(initialName, name => name.trim() ? name : null), 'NAME');
      this.appendDummyInput().appendField(count, 'COUNT').appendField('layers · default width')
        .appendField(new Blockly.FieldNumber(8, 1, 4096, 1), 'DEFAULT_WIDTH');
      this.setInputsInline(false);
      this.setColour(colour);
      this.setTooltip('Define a group of layers. Use component width in any number socket. Drag a copy from Components into a model.');
      count.setValidator(n => { resize(Number(n)); return n; });
      resize(2);
      this.saveExtraState = () => ({ count: size });
      this.loadExtraState = state => count.setValue(state.count ?? 2);
    },
  };
  Blockly.Blocks[instance] = {
    init(this: Blockly.Block) {
      this.appendDummyInput().appendField('use').appendField<string>(new ComponentName(), 'NAME');
      this.appendValueInput('WIDTH').setCheck('Number').appendField('width');
      this.appendDummyInput().appendField(new Blockly.FieldDropdown([
        ['separate weights', 'own'], ['shared weights', 'shared'],
      ]), 'WEIGHTS');
      this.setInputsInline(false);
      this.setOutput(true, 'Layer');
      this.setColour(colour);
      this.setTooltip('Use in Sequential, Add layer or Apply. Shared calls with this name reuse the same weights in one model. Keep their widths and input shapes equal.');
    },
  };
  Blockly.Blocks[width] = {
    init(this: Blockly.Block) {
      this.appendDummyInput().appendField('component width');
      this.setOutput(true, 'Number');
      this.setColour(colour);
      this.setTooltip('The width supplied when using this component. Place inside a component definition.');
    },
  };
}

export function reusableComponents(workspace: Blockly.Workspace) {
  const defs = componentDefs(workspace);
  const items = defs.map(b => instanceState(nameOf(b), Number(b.getFieldValue('DEFAULT_WIDTH'))));
  return [
    ...items, definitionState(nextComponentName(workspace)), { type: width },
    ...(!items.length ? [instanceState()] : []),
  ].map(state => ({ kind: 'block', ...state }));
}

export function componentMenu(ws: Blockly.WorkspaceSvg, save: (source: Blockly.BlockSvg) => void) {
  const registry = Blockly.ContextMenuRegistry.registry;
  const ids = ['gf_save_component_' + ws.id, 'gf_apply_component_' + ws.id];
  const scopeType = Blockly.ContextMenuRegistry.ScopeType.BLOCK;
  registry.register({
    scopeType, id: ids[0], weight: 2, displayText: 'Save layers as component…',
    preconditionFn: ({ block }) => block?.workspace === ws && block.type === 'gradflow_sequential'
      && !block.isShadow() && Number(block.getFieldValue('COUNT')) > 0 ? 'enabled' : 'hidden',
    callback: ({ block }) => { if (block) save(block); },
  });
  registry.register({
    scopeType, id: ids[1], weight: 2, displayText: 'Use this component',
    preconditionFn: ({ block }) => block?.workspace === ws && block.type === definition ? 'enabled' : 'hidden',
    callback: ({ block }) => {
      if (!block) return;
      const { x, y } = block.getRelativeToSurfaceXY();
      const state = instanceState(nameOf(block), Number(block.getFieldValue('DEFAULT_WIDTH')));
      const call = Blockly.serialization.blocks.append({ ...state, x: x + block.width + 36, y }, ws, { recordUndo: true });
      (call as Blockly.BlockSvg).select();
    },
  });
  return () => ids.forEach(id => registry.unregister(id));
}

/** Copy one contiguous range, retaining variable references but giving all blocks fresh IDs. */
export function saveComponent(
  source: Blockly.Block, name: string, from: number, through: number, variableWidth: number | null, replace: boolean,
): Blockly.Block {
  const ws = source.workspace;
  const count = Number(source.getFieldValue('COUNT'));
  const state = Blockly.serialization.blocks.save(source, { saveIds: false, doFullSerialization: false });
  if (!state || from < 1 || through > count || through < from) throw new Error('Choose a range of layers.');
  if (!name.trim() || componentDefs(ws).some(b => nameOf(b) === name.trim())) throw new Error('Give the component a unique name.');
  const size = through - from + 1;
  const def: State = {
    type: definition, fields: { NAME: name.trim(), COUNT: size, DEFAULT_WIDTH: variableWidth ?? 8 },
    inputs: {}, extraState: { count: size },
  };
  for (let i = 0; i < size; i++) {
    const slot = state.inputs?.['LAYER' + (i + from - 1)];
    const child = slot?.block ?? slot?.shadow;
    if (!child) throw new Error('Connect a layer in slot ' + (i + from) + ' first.');
    const units = child.inputs?.UNITS;
    const value = units?.block ?? units?.shadow;
    if (variableWidth && child.type === 'gradflow_linear' && value?.type === 'math_number' &&
        Number(value.fields?.NUM) === variableWidth) {
      child.inputs!.UNITS = { block: { type: width } };
    }
    def.inputs!['LAYER' + i] = { block: child };
  }
  const pos = source.getRelativeToSurfaceXY();
  def.x = pos.x + Math.max((source as Blockly.BlockSvg).width || 260, 310 + name.length * 7) + 54;
  def.y = pos.y;
  const group = Blockly.Events.getGroup();
  Blockly.Events.setGroup(group || true);
  try {
    const created = Blockly.serialization.blocks.append(def, ws, { recordUndo: true });
    if (replace) {
      const inputs: NonNullable<State['inputs']> = {};
      let index = 0;
      for (let i = 1; i <= count; i++) {
        if (i === from) inputs['LAYER' + index++] = { block: instanceState(name.trim(), variableWidth ?? 8) };
        if (i < from || i > through) {
          const slot = state.inputs?.['LAYER' + (i - 1)];
          if (slot) inputs['LAYER' + index] = slot;
          index++;
        }
      }
      const updated = Blockly.serialization.blocks.append({
        ...state, x: pos.x, y: pos.y, inputs, fields: { ...state.fields, COUNT: index }, extraState: { count: index },
      }, ws, { recordUndo: true });
      const parent = source.outputConnection?.targetConnection;
      source.dispose(false);
      if (parent) parent.connect(updated.outputConnection!);
    }
    return created;
  } finally {
    Blockly.Events.setGroup(group);
  }
}
