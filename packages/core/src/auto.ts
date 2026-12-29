import { GradflowError, isDataset, isNode, isTensor, type Value } from './ir';
import type { AstBlock } from './interpreter';

export interface SampleInfo {
  shape?: number[];
  classes?: number;
  target?: number[];
  tokens?: number;
}

/** Infer only from the connected data, never from test rows or fitted weights. */
export function autoSize(key: string, info: SampleInfo, id?: string): number | number[] | undefined {
  const size = info.shape?.at(-1);
  switch (key) {
    case 'shape': return info.shape?.slice();
    case 'features': return size;
    case 'half': return size ? Math.max(1,Math.floor(size/2)) : undefined;
    case 'double': return size ? size*2 : undefined;
    case 'hidden': return size ? Math.max(8, Math.min(256, 2 ** Math.ceil(Math.log2(size * 2)))) : undefined;
    case 'heads': return size ? [8,4,2,1].find(n => size % n === 0) : undefined;
    case 'vocab': return info.tokens;
    case 'binary': {
      if (info.classes && info.classes !== 2) throw new GradflowError('Binary classification needs exactly two classes.', { blockId: id });
      return 1;
    }
    case 'regression': return info.target?.at(-1) ?? 1;
    case 'output': return info.classes || info.target?.at(-1) || (info.classes === 0 ? 1 : undefined);
    case 'classes': return info.classes || undefined;
    default: throw new GradflowError('Choose an automatic dimension.', { blockId: id });
  }
}

export function autoValue(block: AstBlock, source: Value): Value {
  const id = block.id;
  const mode = block.type === 'gradflow_auto_shape' ? 'shape' : String(block.fields?.MODE ?? 'output');
  const info: SampleInfo = {};
  if (isDataset(source)) {
    info.shape = source.sampleShape?.slice() ?? [source.featureNames.length];
    info.classes = source.classes.length;
    info.target = [1];
  } else if (isTensor(source)) {
    const sample = source.shape.slice(1);
    info.shape = sample.length ? sample : [1];
    info.target = info.shape;
    info.classes = source.classNames?.length ?? 0;
    if (mode === 'classes' && !info.classes) {
      let max = -1;
      for (const n of source.data) {
        if (n===-1) continue;
        if (!Number.isInteger(n) || n < 0 || n >= 4096) throw new GradflowError('Use non-negative integer class IDs from 0 to 4095.', { blockId: id });
        max = Math.max(n, max);
      }
      info.classes = max + 1;
    }
  } else if (isNode(source)) {
    info.shape = source.shape;
  } else if (source instanceof Map) {
    info.tokens = source.size;
  }
  const value = autoSize(mode, info, id);
  if (!value) throw new GradflowError('Cannot infer this size from the connected value.', { blockId: id,
    hint: 'Use training data for output units, a tensor or connection for dimensions, or a token dictionary for vocabulary size.' });
  return value;
}
