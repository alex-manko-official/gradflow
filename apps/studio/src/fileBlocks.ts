import * as Blockly from 'blockly';
import type { CategoryDef } from './blocks';

const colour = '#527568';
const formats = [['CSV', 'csv'], ['JSON', 'json'], ['TXT', 'txt']];
const file = { type: 'input_value', name: 'FILE', check: 'String' };
const model = { type: 'input_value', name: 'MODEL', check: 'Model' };
const variable = (name: string) => ({ type: 'field_gradflow_variable', name: 'NAME', variable: name });
const stmt = { previousStatement: null, nextStatement: null, colour };

export const FILE_CATEGORY: CategoryDef = {
  id: 'files', label: 'Files', hint: 'Read data, write results, save and load models', colour,
  blocks: ['gradflow_read_file', 'gradflow_write_file', 'gradflow_choose_file',
    'gradflow_save_model', 'gradflow_load_model', 'gradflow_save_weights', 'gradflow_load_weights'],
};

export function defineFileBlocks() {
  const defs = [
    {
      ...stmt, type: 'gradflow_read_file', message0: 'read %1 as %2 → %3',
      args0: [file, { type: 'field_dropdown', name: 'FORMAT', options: [['Auto', 'auto'], ...formats] }, variable('data')],
      tooltip: 'Read CSV as a table, JSON as values, or TXT as text. Use a filename from Files or choose at run time.',
    },
    {
      ...stmt, type: 'gradflow_write_file', message0: 'export %1 as %2 to %3',
      args0: [{ type: 'input_value', name: 'VALUE' }, { type: 'field_dropdown', name: 'FORMAT', options: formats }, file],
      tooltip: 'Write a result to Files. Choose Download there to keep a copy on disk.',
    },
    {
      type: 'gradflow_choose_file', message0: 'choose at run', output: 'String', colour,
      tooltip: 'Pause and ask for a file. Replace this with a text block to reuse a named file.',
    },
    {
      ...stmt, type: 'gradflow_save_model', message0: 'save model %1 to %2', args0: [model, file],
      tooltip: 'Save the trained layers, settings, class labels and weights together. Download from Files.',
    },
    {
      ...stmt, type: 'gradflow_load_model', message0: 'load model %1 → %2', args0: [file, variable('model')],
      tooltip: 'Load a Gradflow model and predict immediately. No training step is needed.',
    },
    {
      ...stmt, type: 'gradflow_save_weights', message0: 'save weights of %1 to %2', args0: [model, file],
      tooltip: 'Save the trained weights and layer state for reuse in a compatible network.',
    },
    {
      ...stmt, type: 'gradflow_load_weights', message0: 'load weights %1 into %2', args0: [file, model],
      tooltip: 'Build and compile the same network first. This replaces its weights.',
    },
  ];
  Blockly.defineBlocksWithJsonArray(defs.filter(d => !Blockly.Blocks[d.type]));
}

export function fileShadow(type: string, name: string): Blockly.serialization.blocks.State | undefined {
  if (name !== 'FILE') return;
  if (type === 'gradflow_read_file' || type.startsWith('gradflow_load_')) return { type: 'gradflow_choose_file' };
  const TEXT = type === 'gradflow_write_file' ? 'results' : 'network';
  return { type: 'text', fields: { TEXT } };
}
