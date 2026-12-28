import { describe, expect, it } from 'vitest';
import type { AstBlock } from '../src/interpreter';
import { GradflowError, isTensor, type Tensor, type Value } from '../src/ir';
import { createIntTensor, createTensor, fromNested, toNested } from '../src/tensor';
import { evalTensorOp, isTensorOp, tensorPython } from '../src/tensorOps';

type Params = Record<string, Value>;
const operation = (op: string): AstBlock => ({ type: 'gradflow_tensor_' + op, id: 'target' });
function run(op: string, inputs: Params, OP = 'add'): Value {
  const block = { ...operation(op), fields: { OP } };
  return evalTensorOp(block, (name, fallback) => Object.hasOwn(inputs, name) ? inputs[name] : fallback);
}
function values(op: string, inputs: Params, OP?: string): Tensor {
  const result = run(op, inputs, OP);
  if (!isTensor(result)) throw new Error('Expected a tensor from ' + op);
  return result;
}
const nested = (op: string, inputs: Params, OP?: string) => toNested(values(op, inputs, OP));
const matrix = fromNested([[1, 2, 3], [4, 5, 6]]);

describe('creating and transforming tensors', () => {
  it('accepts a dimension list, shape reporter, editable text or single dimension', () => {
    expect(nested('zeros', { SHAPE: [2, 2] })).toEqual([[0, 0], [0, 0]]);
    expect(nested('ones', { SHAPE: { kind: 'shape', text: '[2, 3]' } })).toEqual([[1, 1, 1], [1, 1, 1]]);
    expect(values('ones', { SHAPE: '2 × 3' }).shape).toEqual([2, 3]);
    const random = values('random', { SHAPE: 20 });
    expect(random.shape).toEqual([20]);
    expect(random.data.every(value => value >= 0 && value < 1)).toBe(true);
    expect(run('dimensions', { TENSOR: matrix })).toEqual([2, 3]);
    expect(run('to_list', { TENSOR: matrix })).toEqual([[1, 2, 3], [4, 5, 6]]);
    expect(isTensorOp('gradflow_tensor_rows')).toBe(false);
    expect(isTensorOp('gradflow_tensor_cols')).toBe(false);
  });

  it('keeps arange exclusive even for fractional or descending steps', () => {
    expect(nested('arange', { START: 5, END: -1, STEP: -2 })).toEqual([5, 3, 1]);
    expect(nested('arange', { START: 2, END: 7, STEP: 2 })).toEqual([2, 4, 6]);
    expect(values('arange', { START: 0.1, END: 0.4, STEP: 0.1 }).shape).toEqual([3]);
    expect(() => run('arange', { START: 1, END: 0, STEP: 1 })).toThrow(/empty/);
  });

  it('reshapes without mutating its input and infers one missing dimension', () => {
    const shape = [-1, 2];
    const result = values('reshape', { TENSOR: matrix, SHAPE: shape });
    expect(toNested(result)).toEqual([[1, 2], [3, 4], [5, 6]]);
    expect(shape).toEqual([-1, 2]);
    expect(matrix.shape).toEqual([2, 3]);
    expect(nested('flatten', { TENSOR: result })).toEqual([1, 2, 3, 4, 5, 6]);
    expect(() => run('reshape', { TENSOR: matrix, SHAPE: '-1,-1' })).toThrow(/one reshape/);
    expect(() => run('reshape', { TENSOR: matrix, SHAPE: '4, -1' })).toThrow(/evenly/);
  });

  it('transposes nonadjacent axes and preserves integer tensors', () => {
    const TENSOR = createIntTensor([0, 1, 2, 3, 4, 5], [2, 1, 3]);
    const result = values('transpose', { TENSOR, AXIS: 0, OTHER: -1 });
    expect(result.shape).toEqual([3, 1, 2]);
    expect(result.dtype).toBe('int32');
    expect(toNested(result)).toEqual([[[0, 3]], [[1, 4]], [[2, 5]]]);
    expect(nested('transpose', { TENSOR: matrix })).toEqual([[1, 4], [2, 5], [3, 6]]);
  });

  it('adds and removes singleton dimensions and supports scalar round trips', () => {
    const singleton = values('unsqueeze', { TENSOR: 3, AXIS: 0 });
    expect(run('squeeze', { TENSOR: singleton })).toBe(3);
    const TENSOR = values('ones', { SHAPE: [1, 2, 1, 3] });
    expect(values('squeeze', { TENSOR, AXIS: 'all' }).shape).toEqual([2, 3]);
    expect(values('squeeze', { TENSOR, AXIS: -2 }).shape).toEqual([1, 2, 3]);
    expect(values('unsqueeze', { TENSOR, AXIS: -1 }).shape).toEqual([1, 2, 1, 3, 1]);
  });

  it('indexes and slices with zero-based positions, negative offsets and exclusive ends', () => {
    expect(run('get', { TENSOR: matrix, INDICES: [0, 0] })).toBe(1);
    expect(run('get', { TENSOR: matrix, INDICES: '-1, -2' })).toBe(5);
    expect(nested('select', { TENSOR: matrix, AXIS: 1, INDEX: 1 })).toEqual([2, 5]);
    expect(run('select', { TENSOR: fromNested([3, 4, 5]), INDEX: -1 })).toBe(5);
    expect(nested('slice', { TENSOR: matrix, AXIS: -1, START: 0, END: 3, STEP: 2 })).toEqual([[1, 3], [4, 6]]);
    expect(nested('slice', { TENSOR: matrix, AXIS: 1, START: -2, END: -1 })).toEqual([[2], [5]]);
    expect(() => run('get', { TENSOR: matrix, INDICES: [1] })).toThrow(/2 indices/);
    expect(() => run('select', { TENSOR: matrix, AXIS: 1, INDEX: 3 })).toThrow(/out of range/);
  });

  it('concatenates existing axes and stacks new axes without losing data', () => {
    const column = fromNested([[10], [11]]);
    expect(nested('concat', { A: matrix, B: column, AXIS: -1 })).toEqual([[1, 2, 3, 10], [4, 5, 6, 11]]);
    expect(nested('stack', { A: column, B: column, AXIS: 1 })).toEqual([[[10], [10]], [[11], [11]]]);
    expect(nested('stack', { A: fromNested([1, 2]), B: fromNested([3, 4]), AXIS: -1 })).toEqual([[1, 3], [2, 4]]);
    expect(() => run('stack', { A: matrix, B: column })).toThrow(/equal shapes/);
    expect(() => run('concat', { A: matrix, B: column, AXIS: 0 })).toThrow(/cannot concatenate/i);
  });
});

describe('tensor arithmetic', () => {
  it('broadcasts both operands over trailing and leading axes', () => {
    const a = fromNested([[[1], [2]], [[3], [4]]]);
    const b = fromNested([[10, 20, 30]]);
    expect(nested('binary', { A: a, B: b }, 'add')).toEqual([
      [[11, 21, 31], [12, 22, 32]], [[13, 23, 33], [14, 24, 34]],
    ]);
    expect(nested('binary', { A: 10, B: matrix }, 'sub')).toEqual([[9, 8, 7], [6, 5, 4]]);
    expect(nested('binary', { A: matrix, B: 2 }, 'div')).toEqual([[0.5, 1, 1.5], [2, 2.5, 3]]);
    expect(nested('binary', { A: matrix, B: 2 }, 'pow')).toEqual([[1, 4, 9], [16, 25, 36]]);
    expect(nested('binary', { A: matrix, B: fromNested([1, 2, 3]) }, 'mul')).toEqual([[1, 4, 9], [4, 10, 18]]);
    expect(() => run('binary', { A: a, B: matrix }, 'div')).not.toThrow();
    expect(() => run('binary', { A: matrix, B: fromNested([2, 2]) })).toThrow(/broadcast/);
    expect(() => run('binary', { A: matrix, B: 0 }, 'div')).toThrow(/zero/);
  });

  it('multiplies vectors and matrices using the inner dimensions', () => {
    const v = fromNested([1, 2, 3]);
    const w = fromNested([1, 2]);
    expect(run('dot', { A: v, B: v })).toBe(14);
    expect(run('matmul', { A: v, B: v })).toBe(14);
    expect(nested('matmul', { A: matrix, B: v })).toEqual([14, 32]);
    expect(nested('matmul', { A: w, B: matrix })).toEqual([9, 12, 15]);
    const transposed = values('transpose', { TENSOR: matrix });
    expect(nested('matmul', { A: matrix, B: transposed })).toEqual([[14, 32], [32, 77]]);
    expect(() => run('dot', { A: matrix, B: matrix })).toThrow(/two vectors/);
    expect(() => run('matmul', { A: matrix, B: matrix })).toThrow(/cannot multiply/i);
  });

  it('broadcasts matrix products over multiple batch dimensions', () => {
    const A = createTensor([1, 2, 3, 4], [2, 1, 1, 2]);
    const B = createTensor([1, 0, 0, 1, 1, 1], [3, 2, 1]);
    expect(nested('matmul', { A, B })).toEqual([[[[1]], [[2]], [[3]]], [[[3]], [[4]], [[7]]]]);
  });

  it('reduces all values or one axis, keeping first indices on ties', () => {
    expect(run('sum', { TENSOR: matrix })).toBe(21);
    expect(run('mean', { TENSOR: matrix, AXIS: 'all' })).toBe(3.5);
    expect(nested('mean', { TENSOR: matrix, AXIS: '0' })).toEqual([2.5, 3.5, 4.5]);
    expect(nested('sum', { TENSOR: matrix, AXIS: 1 })).toEqual([6, 15]);
    expect(nested('max', { TENSOR: matrix, AXIS: 0 })).toEqual([4, 5, 6]);
    expect(nested('min', { TENSOR: matrix, AXIS: -1 })).toEqual([1, 4]);
    expect(run('argmax', { TENSOR: matrix })).toBe(5);
    const TENSOR = fromNested([[4, 4, 3], [-2, 0, 0]]);
    const indices = values('argmax', { TENSOR, AXIS: 1 });
    expect(indices.dtype).toBe('int32');
    expect(toNested(indices)).toEqual([0, 1]);
    expect(run('argmax', { TENSOR: fromNested([5, 7, 9]), AXIS: 0 })).toBe(2);
  });

  it('computes population standard deviation and stable sums', () => {
    expect(run('std', { TENSOR: fromNested([1]) })).toBe(0);
    expect(run('std', { TENSOR: fromNested([1000000, 1000002]) })).toBe(1);
    expect(run('sum', { TENSOR: fromNested([1e25, 1, -1e25]) })).toBe(1);
    expect(nested('std', { TENSOR: matrix, AXIS: 0 })).toEqual([1.5, 1.5, 1.5]);
    expect(run('std', { TENSOR: matrix })).toBeCloseTo(Math.sqrt(35 / 12), 6);
  });
});

describe('validation and PyTorch previews', () => {
  it('rejects invalid input and oversized allocations before producing a tensor', () => {
    const invalid: [string, Params][] = [
      ['zeros', { SHAPE: [2, 0] }], ['ones', { SHAPE: '1.5, 2' }], ['zeros', { SHAPE: '1,,3' }],
      ['zeros', { SHAPE: '65536, 65536' }], ['random', { SHAPE: Array(17).fill(1) }],
      ['arange', { START: 0, END: 10, STEP: 0 }], ['mean', { TENSOR: matrix, AXIS: 2 }],
      ['get', { TENSOR: matrix, INDICES: [0, 0.5] }], ['flatten', { TENSOR: 'x' }],
      ['binary', { A: values('ones', { SHAPE: [3000, 1] }), B: values('ones', { SHAPE: [1, 3000] }) }],
    ];
    for (const [op, inputs] of invalid) {
      expect(() => run(op, inputs)).toThrow(expect.objectContaining({ blockId: 'target' }));
    }
    const large = values('zeros', { SHAPE: [500, 500] });
    expect(() => run('matmul', { A: large, B: large })).toThrow(/too large/);
    expect(() => createTensor([NaN], [1])).toThrow(GradflowError);
    expect(() => fromNested([1e50])).toThrow(GradflowError);
    expect(() => fromNested([[1, 2], [1]])).toThrow(/rectangular/);
    const cycle: unknown[] = [];
    cycle.push(cycle);
    expect(() => fromNested(cycle)).toThrow(GradflowError);
  });

  it('mirrors dimensions, step and standard deviation conventions in Python', () => {
    const text = (TEXT: string): AstBlock => ({ type: 'text', fields: { TEXT }, id: 'str' });
    const expr = (child: AstBlock | null) => child?.id ?? 'None';
    const TENSOR = { block: { type: 'variables_get', id: 'x' } };
    expect(tensorPython({ ...operation('std'), inputs: { TENSOR, AXIS: text('all') } }, expr))
      .toBe('torch.std(x.float(), correction=0).item()');
    expect(tensorPython({ ...operation('argmax'), inputs: { TENSOR, AXIS: text('-1') } }, expr))
      .toBe('torch.argmax(x, dim=-1)');
    expect(tensorPython({ ...operation('reshape'), inputs: { TENSOR, SHAPE: text('3, -1') } }, expr))
      .toBe('torch.reshape(x, [3, -1])');
    expect(tensorPython({ ...operation('slice'), inputs: { TENSOR, AXIS: text('1'), END: { type: 'math_number', id: '3' } } }, expr))
      .toBe('x[:, 0:3]');
    expect(tensorPython({ type: 'gradflow_tensor_rows', id: 'old' }, expr)).toBeUndefined();
  });
});
