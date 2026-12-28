import { GradflowError, type Value } from './ir';

export const INPUT_TYPES = ['text', 'integer', 'number', 'boolean', 'list'] as const;
export type InputType = (typeof INPUT_TYPES)[number];
export interface InputRequest {
  prompt: string;
  type: InputType;
  blockId: string;
}

const decimal = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;
const isDecimal = (s: string) => decimal.test(s) && Number.isFinite(Number(s));

/** JSON lists may be nested. Keep their contents in Gradflow's value domain. */
function validateList(value: unknown, depth = 0): void {
  if (depth > 32) throw new GradflowError('Lists may be nested up to 32 levels deep.');
  if (Array.isArray(value)) {
    for (const item of value) validateList(item, depth + 1);
  } else if (value !== null && typeof value !== 'string' && typeof value !== 'boolean' && !Number.isFinite(value)) {
    throw new GradflowError('Use numbers, text, booleans or lists here.');
  }
}

/** Parse a single reply. The terminal keeps the prompt open on a validation error. */
export function parseInput(text: string, type: InputType): Value {
  const s = text.trim();
  switch (type) {
    case 'text': return text;
    case 'integer':
      if (/^[+-]?\d+$/.test(s) && Number.isSafeInteger(Number(s))) return Number(s);
      throw new GradflowError('Enter a whole number, such as 12.');
    case 'number':
      if (isDecimal(s)) return Number(s);
      throw new GradflowError('Enter a number, such as 3.5 or 1e-3.');
    case 'boolean':
      if (/^(true|yes|y|1)$/i.test(s)) return true;
      if (/^(false|no|n|0)$/i.test(s)) return false;
      throw new GradflowError('Enter yes or no, true or false, 1 or 0.');
    case 'list': {
      if (s.startsWith('[')) {
        let parsed: unknown;
        try { parsed = JSON.parse(s); }
        catch { throw new GradflowError('Enter a list like [1, 2] or ["a", "b"].'); }
        validateList(parsed);
        return parsed as Value[];
      }
      if (!s || /(?:^,|,$|,\s*,|[\[\]{}"])/.test(s)) {
        throw new GradflowError('Enter space- or comma-separated values, or a list like [1, 2].');
      }
      const parts = s.includes(',') ? s.split(/\s*,\s*/) : s.split(/\s+/);
      return parts.map(part => isDecimal(part) ? Number(part) : part);
    }
    default: throw new GradflowError('Unknown input type.');
  }
}
