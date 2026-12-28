import * as tf from '@tensorflow/tfjs-core';
import { GradflowError, type Value } from './ir';

/** A portable, bounded postfix program. No source strings are evaluated. */
const variables = ['x', 'pred', 'target', 'weight', 'grad', 'lr', 'state', 'step'] as const;
const unary = {
  neg: tf.neg, abs: tf.abs, square: tf.square, sqrt: tf.sqrt, exp: tf.exp, log: tf.log,
  tanh: tf.tanh, sigmoid: tf.sigmoid, relu: tf.relu, softplus: tf.softplus, sin: tf.sin, cos: tf.cos,
};
const binary = { add: tf.add, sub: tf.sub, mul: tf.mul, div: tf.div, min: tf.minimum, max: tf.maximum };
type Variable = typeof variables[number];
export type FormulaCode = (number | Variable | keyof typeof unary | keyof typeof binary)[];
export type Formula = { readonly kind: 'formula'; readonly code: FormulaCode };
export type FormulaUse = 'activation' | 'loss' | 'update' | 'state' | 'expression';
const allowed = {
  activation: ['x', 'weight'], loss: ['pred', 'target'],
  update: ['weight', 'grad', 'lr', 'state', 'step'], state: ['weight', 'grad', 'lr', 'state', 'step'],
  expression: [...variables],
};

export function parseFormula(raw: unknown, use: FormulaUse, blockId?: string): FormulaCode {
  const fail = (message: string): never => { throw new GradflowError(message, { blockId }); };
  if (!Array.isArray(raw) || !raw.length || raw.length > 96) return fail('A formula needs 1 to 96 terms and operations.');
  let count = 0;
  for (const token of raw) {
    if (typeof token === 'number' && Number.isFinite(Math.fround(token))) count++;
    else if (typeof token !== 'string') return fail('Use a finite number or a formula block.');
    else if (Object.hasOwn(unary, token)) {
      if (!count) return fail('A formula input is missing.');
    } else if (Object.hasOwn(binary, token)) {
      if (count < 2) return fail('Connect both inputs of the formula.');
      count--;
    } else if ((allowed[use] as readonly string[]).includes(token)) count++;
    else return fail('Unknown term for this formula. Available arguments are ' + allowed[use].join(', ') + '.');
  }
  if (count !== 1) return fail('Connect one complete formula.');
  if (use === 'activation' && !raw.includes('x')) return fail('An activation must use x.');
  if (use === 'loss' && (!raw.includes('pred') || !raw.includes('target'))) {
    return fail('A custom loss must use both prediction and target.');
  }
  return raw.slice() as FormulaCode;
}

export function codeOf(value: Value, use: FormulaUse, id?: string): FormulaCode {
  const raw = typeof value === 'number' ? [value] :
    value && typeof value === 'object' && 'kind' in value && value.kind === 'formula' ? value.code : null;
  return parseFormula(raw, use, id);
}

export function runFormula(code: FormulaCode, args: Partial<Record<Variable, tf.Tensor>>): tf.Tensor {
  return tf.tidy(() => {
    const stack: tf.Tensor[] = [];
    for (const term of code) {
      if (typeof term === 'number') stack.push(tf.scalar(term));
      else if (Object.hasOwn(unary, term)) stack.push(unary[term as keyof typeof unary](stack.pop()!));
      else if (Object.hasOwn(binary, term)) {
        const right = stack.pop()!;
        stack.push(binary[term as keyof typeof binary](stack.pop()!, right));
      } else {
        const argument = args[term as Variable];
        if (!argument) throw new GradflowError('Missing argument for the formula.');
        stack.push(argument);
      }
    }
    return stack[0];
  });
}
