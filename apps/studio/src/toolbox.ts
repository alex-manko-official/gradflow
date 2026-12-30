import { CATEGORIES, type CategoryDef } from './blocks';
import { paletteBlock } from './spawn';
import { reusableModules } from './moduleBlocks';
import { reusableComponents } from './componentBlocks';
import * as Blockly from 'blockly';

/** Rebuild variable reporters and function calls from the active project on demand. */
export function registerProjectToolbox(ws: Blockly.WorkspaceSvg) {
  ws.registerToolboxCategoryCallback('GF_MODULES', reusableModules);
  ws.registerToolboxCategoryCallback('GF_COMPONENTS', reusableComponents);
  ws.registerButtonCallback('GF_NEW_VARIABLE', () => {
    Blockly.Variables.createVariableButtonHandler(ws, () => ws.getToolbox()?.refreshSelection());
  });
  ws.registerToolboxCategoryCallback('GF_VARIABLES', workspace => {
    const category = CATEGORIES.find(cat => cat.id === 'variables')!;
    const variables = workspace.getAllVariables();
    const templates = category.blocks.filter(t => t !== 'variables_get' || !variables.length);
    return [
      { kind: 'button', text: '+ New variable', callbackkey: 'GF_NEW_VARIABLE' },
      ...variables.map(v => ({
        kind: 'block', type: 'variables_get', fields: { VAR: { id: v.getId(), name: v.name, type: v.type } },
      })),
      ...templates.map(type => ({ kind: 'block', ...paletteBlock(type) })),
    ];
  });
  ws.registerToolboxCategoryCallback('GF_FUNCTIONS', workspace => {
    const calls = workspace.getTopBlocks(true).filter(b => b.type === 'eidovel_define').flatMap(def => {
      const NAME = def.getFieldValue('NAME');
      const ARGC = def.getFieldValue('ARGC');
      return ['eidovel_call', 'eidovel_call_stmt'].map(type => ({
        kind: 'block', type, fields: { NAME, ARGC }, extraState: { argc: Number(ARGC) },
      }));
    });
    const category = CATEGORIES.find(cat => cat.id === 'functions')!;
    const templates = category.blocks.filter(t => !calls.length || !t.startsWith('eidovel_call'));
    return [...templates.map(type => ({ kind: 'block', ...paletteBlock(type) })), ...calls];
  });
}

/** Blockly handles collapse, keyboard navigation and rendering the actual flyout. */
export function buildPaletteToolbox(categories: CategoryDef[] = CATEGORIES) {
  const group = (name: string, children: CategoryDef[]) => ({
    kind: 'category',
    name,
    expanded: name !== 'Competitions',
    cssconfig: { row: 'blocklyTreeRow gf-group', label: 'blocklyTreeLabel gf-group-label' },
    contents: children.map((cat) => ({
      kind: 'category',
      id: cat.id,
      name: cat.label,
      colour: cat.colour,
      tooltip: cat.hint,
      cssconfig: { icon: `gf-cat-dot gf-cat-${cat.id}` },
      ...(cat.id === 'variables' || cat.id === 'functions' || cat.id === 'components' || cat.id === 'modules' || cat.id === 'shelf'
        ? { custom: 'GF_' + cat.id.toUpperCase() }
        : { contents: cat.blocks.map((type) => ({ kind: 'block', ...paletteBlock(type) })) }),
    })),
  });
  const competition = categories.filter(c=>c.id.startsWith('comp-'));
  const main=categories.filter(c=>!c.id.startsWith('comp-'));
  const split = main.findIndex((c) => c.id === 'data');
  return {
    kind: 'categoryToolbox',
    contents: [
      ...(competition.length?[group('Competitions',competition)]:[]),
      group('Programming', main.slice(0, split)),
      group('Machine learning', main.slice(split)),
    ],
  };
}
