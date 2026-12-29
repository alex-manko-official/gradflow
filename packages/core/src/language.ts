/** Operations shared by the block interpreter and the Python preview. */
import type { AstBlock } from './interpreter';
import {
  EidovelError, isDictionary, shortType, toBoolean, toNumber, toStringValue,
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
  if (!Number.isInteger(n) || n < 0 || n > 32) throw new EidovelError('Invalid socket count.', { blockId: block.id });
  return n;
}

export const arity = (b: AstBlock) => count(b, 'ARGC', 'argc', 'ARG');
export const pairCount = (b: AstBlock) => count(b, 'COUNT', 'count', 'KEY');

export function asList(value: Value, blockId: string): Value[] {
  if (!Array.isArray(value)) throw new EidovelError(`Expected a list, got ${shortType(value)}.`, { blockId });
  return value as Value[];
}

export function asDictionary(value: Value, blockId: string): Dictionary {
  if (!isDictionary(value)) throw new EidovelError(`Expected a dictionary, got ${shortType(value)}.`, { blockId });
  return value;
}

function index(value: Value, max: number, blockId: string): number {
  const n = toNumber(value, blockId, 'position');
  if (!Number.isInteger(n) || n < 1 || n > max) {
    throw new EidovelError(`Position ${n} is out of range.`, {
      blockId,
      hint: max ? `Use a whole number between 1 and ${max}.` : 'The collection is empty.',
    });
  }
  return n - 1;
}

export function mutateCollection(block: AstBlock, input: Inputs): void {
  const { id, type } = block;
  if (type === 'eidovel_dict_set' || type === 'eidovel_dict_remove') {
    const dictionary = asDictionary(input('DICT'), id);
    const key = toStringValue(input('KEY'));
    if (type === 'eidovel_dict_set') dictionary.set(key, input('VALUE'));
    else dictionary.delete(key);
    return;
  }
  const list = asList(input('LIST'), id);
  const position = () => index(input('INDEX'), list.length + Number(type === 'eidovel_list_insert'), id);
  switch (type) {
    case 'eidovel_list_append':
      list.push(input('VALUE'));
      break;
    case 'eidovel_list_insert':
      list.splice(position(), 0, input('VALUE'));
      break;
    case 'eidovel_list_remove':
      list.splice(position(), 1);
      break;
    case 'eidovel_list_replace':
      list[position()] = input('VALUE');
      break;
    case 'eidovel_list_reverse':
      list.reverse();
      break;
    case 'eidovel_list_sort': {
      const direction = block.fields?.ORDER === 'DESC' ? -1 : 1;
      if (list.every((v) => typeof v === 'number')) list.sort((a, b) => direction * (a - b));
      else if (list.every((v) => typeof v === 'string')) list.sort((a, b) => direction * (a < b ? -1 : a > b ? 1 : 0));
      else throw new EidovelError('Sort needs a list of numbers or a list of text.', { blockId: id });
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
    case 'eidovel_type':
      return valueType(input('VALUE'));
    case 'eidovel_is_type': {
      const value = input('VALUE');
      return valueType(value) === target || (target === 'number' && typeof value === 'number');
    }
    case 'eidovel_convert': {
      const value = input('VALUE');
      switch (target) {
        case 'integer': return Math.trunc(toNumber(value, id));
        case 'number': return toNumber(value, id);
        case 'text': return toStringValue(value);
        case 'boolean': return toBoolean(value);
        case 'list':
          if (typeof value === 'string' || Array.isArray(value)) return [...value];
          if (isDictionary(value)) return Array.from(value.keys());
          throw new EidovelError('Convert text, a dictionary or another list to a list.', { blockId: id });
      }
      throw new EidovelError(`Unknown conversion type "${target}".`, { blockId: id });
    }
    case 'eidovel_dict': {
      const value: Dictionary = new Map();
      for (let i = 0; i < pairCount(block); i++) {
        value.set(toStringValue(input(`KEY${i}`)), input(`VALUE${i}`));
      }
      return value;
    }
    case 'eidovel_dict_get': {
      const dictionary = dict();
      const k = key();
      if (!dictionary.has(k)) {
        throw new EidovelError(`No key "${k}" in this dictionary.`, { blockId: id, hint: 'Use "has key" before reading optional values.' });
      }
      return dictionary.get(k);
    }
    case 'eidovel_dict_keys': return [...dict().keys()];
    case 'eidovel_dict_values': return [...dict().values()];
    case 'eidovel_dict_length': return dict().size;
    case 'eidovel_dict_has': return dict().has(key());
    case 'eidovel_empty_list': return [];
    case 'eidovel_list_contains': return asList(input('LIST'), id).includes(input('VALUE'));
    case 'eidovel_list_slice':
    case 'eidovel_text_slice': {
      const list = type === 'eidovel_list_slice' ? asList(input('LIST'), id) : Array.from(text());
      const start = index(input('START', 1), list.length, id);
      const end = index(input('END', list.length), list.length, id);
      const result = list.slice(start, end + 1);
      return type === 'eidovel_list_slice' ? result : result.join('');
    }
    case 'eidovel_split_text': {
      const separator = toStringValue(input('SEP', ' '));
      return separator ? text().split(separator) : Array.from(text());
    }
    case 'eidovel_replace_text': {
      const find = toStringValue(input('FIND'));
      const replacement = toStringValue(input('WITH'));
      return text().replaceAll(find, () => replacement);
    }
    case 'eidovel_character': {
      const chars = Array.from(text());
      return chars[index(input('INDEX', 1), chars.length, id)];
    }
    default:
      throw new EidovelError(`Unknown language block "${type}".`, { blockId: id });
  }
}
