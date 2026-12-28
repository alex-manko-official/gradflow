/** Operations shared by the block interpreter and the Python preview. */
import type { AstBlock } from './interpreter';
import {
  GradflowError, isDictionary, shortType, toBoolean, toNumber, toStringValue,
  type Dictionary, type Value,
} from './ir';

type Inputs = (name: string, fallback?: Value) => Value;

function count(block: AstBlock, field: string, state: string, prefix: string): number {
  const size = block.fields?.[field] ?? block.extraState?.[state];
  if (size === undefined) {
    const keys = [...Object.keys(block.inputs ?? {}), ...Object.keys(block.fields ?? {})];
    return keys.filter(k => k.startsWith(prefix) && /^\d+$/.test(k.slice(prefix.length))).length;
  }
  const n = Number(size);
  if (!Number.isInteger(n) || n < 0 || n > 32) throw new GradflowError('Invalid socket count.', { blockId: block.id });
  return n;
}

export const arity = (b: AstBlock) => count(b, 'ARGC', 'argc', 'ARG');
export const pairCount = (b: AstBlock) => count(b, 'COUNT', 'count', 'KEY');

export function asList(value: Value, blockId: string): Value[] {
  if (!Array.isArray(value)) throw new GradflowError(`Expected a list, got ${shortType(value)}.`, { blockId });
  return value as Value[];
}

export function asDictionary(value: Value, blockId: string): Dictionary {
  if (!isDictionary(value)) throw new GradflowError(`Expected a dictionary, got ${shortType(value)}.`, { blockId });
  return value;
}

function index(value: Value, max: number, blockId: string): number {
  const n = toNumber(value, blockId, 'position');
  if (!Number.isInteger(n) || n < 1 || n > max) {
    throw new GradflowError(`Position ${n} is out of range.`, {
      blockId,
      hint: max ? `Use a whole number between 1 and ${max}.` : 'The collection is empty.',
    });
  }
  return n - 1;
}

export function mutateCollection(block: AstBlock, input: Inputs): void {
  const { id, type } = block;
  if (type === 'gradflow_dict_set' || type === 'gradflow_dict_remove') {
    const dictionary = asDictionary(input('DICT'), id);
    const key = toStringValue(input('KEY'));
    if (type === 'gradflow_dict_set') dictionary.set(key, input('VALUE'));
    else dictionary.delete(key);
    return;
  }
  const list = asList(input('LIST'), id);
  const position = () => index(input('INDEX'), list.length + Number(type === 'gradflow_list_insert'), id);
  switch (type) {
    case 'gradflow_list_append':
      list.push(input('VALUE'));
      break;
    case 'gradflow_list_insert':
      list.splice(position(), 0, input('VALUE'));
      break;
    case 'gradflow_list_remove':
      list.splice(position(), 1);
      break;
    case 'gradflow_list_replace':
      list[position()] = input('VALUE');
      break;
    case 'gradflow_list_reverse':
      list.reverse();
      break;
    case 'gradflow_list_sort': {
      const direction = block.fields?.ORDER === 'DESC' ? -1 : 1;
      if (list.every((v) => typeof v === 'number')) list.sort((a, b) => direction * (a - b));
      else if (list.every((v) => typeof v === 'string')) list.sort((a, b) => direction * (a < b ? -1 : a > b ? 1 : 0));
      else throw new GradflowError('Sort needs a list of numbers or a list of text.', { blockId: id });
      break;
    }
  }
}

function valueType(v: Value): string {
  if (typeof v === 'number' && Number.isInteger(v)) return 'integer';
  if (typeof v === 'string') return 'text';
  return shortType(v).split(' ')[0];
}

export function evaluateLanguage(block: AstBlock, input: Inputs): Value {
  const { id, type } = block;
  const target = String(block.fields?.TYPE ?? 'number');
  const dict = () => asDictionary(input('DICT'), id);
  const key = () => toStringValue(input('KEY'));
  const text = () => toStringValue(input('TEXT'));
  switch (type) {
    case 'gradflow_type':
      return valueType(input('VALUE'));
    case 'gradflow_is_type': {
      const value = input('VALUE');
      return valueType(value) === target || (target === 'number' && typeof value === 'number');
    }
    case 'gradflow_convert': {
      const value = input('VALUE');
      switch (target) {
        case 'integer': return Math.trunc(toNumber(value, id));
        case 'number': return toNumber(value, id);
        case 'text': return toStringValue(value);
        case 'boolean': return toBoolean(value);
        case 'list':
          if (typeof value === 'string' || Array.isArray(value)) return [...value];
          if (isDictionary(value)) return Array.from(value.keys());
          throw new GradflowError('Convert text, a dictionary or another list to a list.', { blockId: id });
      }
      throw new GradflowError(`Unknown conversion type "${target}".`, { blockId: id });
    }
    case 'gradflow_dict': {
      const value: Dictionary = new Map();
      for (let i = 0; i < pairCount(block); i++) {
        value.set(toStringValue(input(`KEY${i}`)), input(`VALUE${i}`));
      }
      return value;
    }
    case 'gradflow_dict_get': {
      const dictionary = dict();
      const k = key();
      if (!dictionary.has(k)) {
        throw new GradflowError(`No key "${k}" in this dictionary.`, { blockId: id, hint: 'Use "has key" before reading optional values.' });
      }
      return dictionary.get(k);
    }
    case 'gradflow_dict_keys': return [...dict().keys()];
    case 'gradflow_dict_values': return [...dict().values()];
    case 'gradflow_dict_length': return dict().size;
    case 'gradflow_dict_has': return dict().has(key());
    case 'gradflow_empty_list': return [];
    case 'gradflow_list_contains': return asList(input('LIST'), id).includes(input('VALUE'));
    case 'gradflow_list_slice':
    case 'gradflow_text_slice': {
      const list = type === 'gradflow_list_slice' ? asList(input('LIST'), id) : Array.from(text());
      const start = index(input('START', 1), list.length, id);
      const end = index(input('END', list.length), list.length, id);
      const result = list.slice(start, end + 1);
      return type === 'gradflow_list_slice' ? result : result.join('');
    }
    case 'gradflow_split_text': {
      const separator = toStringValue(input('SEP', ' '));
      return separator ? text().split(separator) : Array.from(text());
    }
    case 'gradflow_replace_text': {
      const find = toStringValue(input('FIND'));
      const replacement = toStringValue(input('WITH'));
      return text().replaceAll(find, () => replacement);
    }
    case 'gradflow_character': {
      const chars = Array.from(text());
      return chars[index(input('INDEX', 1), chars.length, id)];
    }
    default:
      throw new GradflowError(`Unknown language block "${type}".`, { blockId: id });
  }
}
