import * as Blockly from 'blockly';
import type { CategoryDef } from './blocks';
import { COLORS } from './theme';

const dictionary = '#99712A';
const functions = '#955782';
const control = COLORS.control;
const lists = COLORS.lists;
const text = COLORS.text;

export const LANGUAGE_CATEGORIES: CategoryDef[] = [
  {
    id: 'variables', label: 'Variables', colour: COLORS.output, hint: 'Get, set, change and convert values',
    blocks: ['variables_get', 'gradflow_set', 'gradflow_change', 'gradflow_type', 'gradflow_is_type', 'gradflow_convert', 'logic_null'],
  },
  {
    id: 'control', label: 'Control', colour: control, hint: 'Conditions, loops and flow control',
    blocks: [
      'gradflow_if', 'controls_if', 'gradflow_repeat', 'gradflow_while', 'gradflow_until', 'gradflow_forever',
      'gradflow_for', 'gradflow_for_each', 'gradflow_for_dict', 'gradflow_break', 'gradflow_continue',
      'gradflow_wait', 'gradflow_stop',
    ],
  },
  {
    id: 'operators', label: 'Operators', colour: COLORS.operators, hint: 'Boolean values, logic and comparisons',
    blocks: ['logic_boolean', 'logic_compare', 'logic_operation', 'logic_negate', 'logic_ternary'],
  },
  {
    id: 'math', label: 'Math', colour: COLORS.data, hint: 'Numbers, arithmetic, rounding and random integers',
    blocks: ['math_number', 'math_arithmetic', 'math_single', 'math_round', 'math_trig', 'math_modulo', 'math_random_int', 'math_constrain'],
  },
  {
    id: 'text', label: 'Text', colour: text, hint: 'Join, split, replace and edit text',
    blocks: [
      'text', 'text_join', 'text_length', 'text_isEmpty', 'text_changeCase', 'text_trim',
      'gradflow_split_text', 'gradflow_replace_text', 'gradflow_character', 'gradflow_text_slice',
    ],
  },
  {
    id: 'lists', label: 'Lists', colour: lists, hint: 'Create, edit and reorder lists',
    blocks: [
      'lists_create_with', 'gradflow_empty_list', 'gradflow_list_item', 'gradflow_list_length',
      'gradflow_list_append', 'gradflow_list_insert', 'gradflow_list_remove', 'gradflow_list_replace',
      'gradflow_list_contains', 'gradflow_list_slice', 'gradflow_list_sort', 'gradflow_list_reverse',
    ],
  },
  {
    id: 'dictionaries', label: 'Dictionaries', colour: dictionary, hint: 'Store values by key',
    blocks: [
      'gradflow_dict', 'gradflow_dict_get', 'gradflow_dict_set', 'gradflow_dict_remove',
      'gradflow_dict_has', 'gradflow_dict_keys', 'gradflow_dict_values', 'gradflow_dict_length',
    ],
  },
  {
    id: 'functions', label: 'Functions', colour: functions, hint: 'Define and call functions with local variables',
    blocks: ['gradflow_define', 'gradflow_call', 'gradflow_call_stmt', 'gradflow_return'],
  },
];

type Arg = Record<string, unknown>;

/** Preserve Blockly's rename/delete commands and the saved {id} variable format. */
class GradflowVariable extends Blockly.FieldVariable {
  private readonly createId = Blockly.utils.idGenerator.genUid();

  override getOptions(useCache?: boolean): ReturnType<Blockly.FieldVariable['getOptions']> {
    return [['+ New variable…', this.createId], ...super.getOptions(useCache)];
  }

  protected override onItemSelected_(menu: Blockly.Menu, item: Blockly.MenuItem): void {
    if (item.getValue() !== this.createId) return super.onItemSelected_(menu, item);
    const block = this.getSourceBlock();
    if (!block || block.isDeadOrDying()) return;
    Blockly.Variables.createVariableButtonHandler(block.workspace, name => {
      if (!name || block.isDeadOrDying()) return;
      const variable = block.workspace.getVariable(name);
      if (variable) this.setValue(variable.getId());
    });
  }
}

const slot = (name: string, check?: string): Arg => ({ type: 'input_value', name, ...(check ? { check } : {}) });
const variable = (name: string, initial: string): Arg => ({ type: 'field_gradflow_variable', name, variable: initial });
const select = (name: string, options: string[][]): Arg => ({ type: 'field_dropdown', name, options });
const types = ['number', 'integer', 'text', 'boolean', 'list'];
const typeMenu = (extra: string[] = []) => select('TYPE', [...types, ...extra].map(t => [t, t]));
const value = slot('VALUE');
const list = slot('LIST', 'Array');
const dict = slot('DICT', 'Dictionary');
const key = slot('KEY');
const index = slot('INDEX', 'Number');
const bounds = [slot('START', 'Number'), slot('END', 'Number')];
const spanTip = 'Positions start at 1. Both end points are included.';

function block(type: string, colour: string, message0: string, args0: Arg[], output: string | null | false, tooltip: string) {
  return {
    type: 'gradflow_' + type, colour, message0, args0, tooltip, inputsInline: true,
    ...(output === false ? { previousStatement: null, nextStatement: null } : { output }),
  };
}

function loop(type: string, message: string, args: Arg[], tip: string) {
  return {
    ...block(type, control, message, args, false, tip),
    message1: '%1', args1: [{ type: 'input_statement', name: 'DO' }],
  };
}

const definitions = [
  block('type', COLORS.output, 'type of %1', [value], 'String', 'Read the type of a value.'),
  block('is_type', COLORS.output, 'is %1 a %2 ?', [value, typeMenu(['dictionary', 'null', 'model', 'tensor', 'dataset', 'table'])], 'Boolean', 'Integers are also numbers.'),
  block('convert', COLORS.output, 'convert %1 to %2', [value, typeMenu()], null, 'Convert a value. Integer conversion drops the fractional part.'),

  loop('while', 'while %1', [slot('COND', 'Boolean')], 'Repeat as long as the condition is true.'),
  loop('until', 'repeat until %1', [slot('COND', 'Boolean')], 'Stop when the condition is true.'),
  loop('forever', 'forever', [], 'Repeat until break or Stop.'),
  loop('for', 'for %1 from %2 to %3 step %4', [variable('VAR', 'i'), slot('FROM', 'Number'), slot('TO', 'Number'), slot('STEP', 'Number')], 'Count by whole numbers, including the end point. Use a negative step to count down.'),
  loop('for_each', 'for each %1 in %2', [variable('VAR', 'item'), list], 'Visit the items in a copy of the list.'),
  loop('for_dict', 'for each %1, %2 in %3', [variable('KEY', 'key'), variable('VAR', 'value'), dict], 'Visit each key and value in insertion order.'),
  block('break', control, 'break', [], false, 'Leave the innermost loop.'),
  block('continue', control, 'continue', [], false, 'Skip to the next iteration.'),

  block('split_text', text, 'split %1 by %2', [slot('TEXT'), slot('SEP')], 'Array', 'Split text into a list. An empty separator splits characters.'),
  block('replace_text', text, 'replace %1 with %2 in %3', [slot('FIND'), slot('WITH'), slot('TEXT')], 'String', 'Replace every occurrence.'),
  block('character', text, 'character %1 of %2', [index, slot('TEXT')], 'String', 'Positions start at 1.'),
  block('text_slice', text, 'substring %1 from %2 to %3', [slot('TEXT'), ...bounds], 'String', spanTip),

  block('empty_list', lists, 'empty list', [], 'Array', 'Create a new empty list.'),
  block('list_append', lists, 'append %1 to %2', [value, list], false, 'Add a value to the end of the list.'),
  block('list_insert', lists, 'insert %1 at %2 in %3', [value, index, list], false, 'Insert before the given position, counting from 1.'),
  block('list_remove', lists, 'remove item %1 from %2', [index, list], false, 'Remove one item, counting from 1.'),
  block('list_replace', lists, 'replace item %1 of %2 with %3', [index, list, value], false, 'Replace one item, counting from 1.'),
  block('list_contains', lists, '%1 contains %2 ?', [list, value], 'Boolean', 'Check if an item is in the list.'),
  block('list_slice', lists, 'slice %1 from %2 to %3', [list, ...bounds], 'Array', spanTip),
  block('list_sort', lists, 'sort %1 %2', [list, select('ORDER', [['ascending', 'ASC'], ['descending', 'DESC']])], false, 'Sort a list of numbers or text in place.'),
  block('list_reverse', lists, 'reverse %1', [list], false, 'Reverse the list in place.'),

  block('dict_get', dictionary, 'get key %1 from %2', [key, dict], null, 'Look up a value by its key.'),
  block('dict_set', dictionary, 'set key %1 of %2 to %3', [key, dict, value], false, 'Create a key or replace its value. Keys are stored as text.'),
  block('dict_remove', dictionary, 'remove key %1 from %2', [key, dict], false, 'Remove a key if present.'),
  block('dict_has', dictionary, '%1 has key %2 ?', [dict, key], 'Boolean', 'Check that a key exists before reading it.'),
  block('dict_keys', dictionary, 'keys of %1', [dict], 'Array', 'A list of keys in insertion order.'),
  block('dict_values', dictionary, 'values of %1', [dict], 'Array', 'A list of values in insertion order.'),
  block('dict_length', dictionary, 'size of %1', [dict], 'Number', 'Count the entries in the dictionary.'),

  block('return', functions, 'return %1', [value], false, 'Leave the function and pass a result back to its caller.'),
];

/** Maintain socket identity when resizing, so connected arguments are preserved. */
function dynamicBlock(type: string) {
  const define = type === 'gradflow_define';
  const pairs = type === 'gradflow_dict';
  const countField = pairs ? 'COUNT' : 'ARGC';
  const stateField = pairs ? 'count' : 'argc';
  Blockly.Blocks[type] = {
    init(this: Blockly.Block) {
      this.setColour(pairs ? dictionary : functions);
      const header = this.appendDummyInput('HEADER');
      if (pairs) {
        header.appendField('dictionary');
        this.setOutput(true, 'Dictionary');
        this.setTooltip('Choose the number of key–value pairs. Choose 0 to create an empty dictionary.');
      } else {
        header.appendField(define ? 'define' : 'call').appendField(new Blockly.FieldTextInput('compute'), 'NAME');
        if (define) {
          this.appendStatementInput('DO');
          this.setTooltip('Choose a name and parameter variables. Right-click to create a call. Variables set inside this function stay local.');
        } else {
          if (type === 'gradflow_call') this.setOutput(true);
          else {
            this.setPreviousStatement(true);
            this.setNextStatement(true);
          }
          this.setTooltip('Use the function name and argument count from its definition.');
        }
      }
      const options = Array.from({ length: 17 }, (_, i): [string, string] => [String(i), String(i)]);
      const size = new Blockly.FieldDropdown(options);
      header.appendField(size, countField).appendField(pairs ? 'pairs' : 'args');
      let length = 0;
      size.setValidator((raw) => {
        const count = Number(raw);
        for (let i = length - 1; i >= count; i--) {
          if (pairs) this.removeInput('KEY' + i);
          this.removeInput((pairs ? 'VALUE' : 'ARG') + i);
        }
        for (let i = length; i < count; i++) {
          const label = String(i + 1);
          if (pairs) {
            this.appendValueInput('KEY' + i).appendField('key ' + label);
            this.appendValueInput('VALUE' + i).appendField('value');
          } else if (define) {
            this.appendDummyInput('ARG' + i).appendField('parameter ' + label)
              .appendField(new GradflowVariable('arg' + label), 'ARG' + i);
            this.moveInputBefore('ARG' + i, 'DO');
          } else {
            this.appendValueInput('ARG' + i).appendField('argument ' + label);
          }
        }
        length = count;
        return raw;
      });
      size.setValue(pairs ? '2' : '1');
      this.setInputsInline(false);
      this.saveExtraState = () => ({ [stateField]: length });
      this.loadExtraState = (state: Record<string, unknown>) => {
        if (state?.[stateField] != null) size.setValue(String(state[stateField]));
      };
    },
  };
}

export function defineLanguageBlocks(): void {
  if (!Blockly.registry.hasItem(Blockly.registry.Type.FIELD, 'field_gradflow_variable')) {
    Blockly.fieldRegistry.register('field_gradflow_variable', GradflowVariable);
  }
  Blockly.defineBlocksWithJsonArray(definitions.filter(d => !Blockly.Blocks[d.type]));
  for (const type of ['gradflow_define', 'gradflow_call', 'gradflow_call_stmt', 'gradflow_dict']) {
    if (!Blockly.Blocks[type]) dynamicBlock(type);
  }
  const registry = Blockly.ContextMenuRegistry.registry;
  for (const type of ['gradflow_call', 'gradflow_call_stmt']) {
    const id = 'create_' + type;
    if (registry.getItem(id)) continue;
    registry.register({
      id, weight: 1, scopeType: Blockly.ContextMenuRegistry.ScopeType.BLOCK,
      displayText: type === 'gradflow_call' ? 'Create call with result' : 'Create call statement',
      preconditionFn: ({ block }) => block?.type === 'gradflow_define' && !block.isInFlyout ? 'enabled' : 'hidden',
      callback: ({ block }) => {
        if (!block) return;
        const { x, y } = block.getRelativeToSurfaceXY();
        const argc = block.getFieldValue('ARGC');
        const fields = { NAME: block.getFieldValue('NAME'), ARGC: argc };
        const call = Blockly.serialization.blocks.append(
          { type, fields, extraState: { argc: Number(argc) }, x: x + 24, y: y + block.height + 16 }, block.workspace,
        );
        (call as Blockly.BlockSvg).select();
      },
    });
  }
}
