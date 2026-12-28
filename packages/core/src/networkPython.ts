import type { AstBlock } from './interpreter';
import { ACTIVATIONS, LOSSES, OPTIMIZERS, type ActivationName, type LossName, type OptimizerName } from './ir';
import { sequentialCount } from './network';

type Expr = (block: AstBlock | null) => string;
type Output = 'softmax' | 'sigmoid';

function child(block: AstBlock, key: string): AstBlock | null {
  const value = block.inputs?.[key];
  if (!value) return null;
  if (Array.isArray(value)) return value[0] ?? null;
  const connection = value as { block?: AstBlock; shadow?: AstBlock };
  return connection.block ?? connection.shadow ?? null;
}

function optimizerCode(block: AstBlock, expr: Expr, params: string): string {
  const name = block.type.slice('gradflow_optimizer_'.length) as OptimizerName;
  const lr = child(block, 'LR');
  return `optim.${OPTIMIZERS[name]}(${params}, lr=${lr ? expr(lr) : '0.01'}${name === 'adamw' ? ', weight_decay=0.01' : ''})`;
}

function lossCode(name: LossName, output?: Output): string {
  switch (name) {
    case 'crossentropy': return output === 'softmax'
      ? 'lambda p, y: nn.NLLLoss()(p.clamp_min(1e-7).log(), y)' : 'nn.CrossEntropyLoss()';
    case 'bce': return output === 'sigmoid' ? 'nn.BCELoss()' : 'nn.BCEWithLogitsLoss()';
    case 'mse': return 'nn.MSELoss()';
    case 'mae': return 'nn.L1Loss()';
    case 'huber': return 'nn.HuberLoss(delta=1.0)';
    case 'custom': return 'custom_loss';
  }
}

function activationCode(key: ActivationName): string {
  return `nn.${ACTIVATIONS[key]}(${key === 'softmax' ? 'dim=-1' : ''})`;
}

/** Resolve widths within a stack, deferring unknown feature dimensions to PyTorch. */
function sequential(block: AstBlock, expr: Expr): string {
  const count = sequentialCount(block);
  const parts: string[] = [];
  let width: string | undefined;
  for (let i = 0; i < count; i++) {
    const layer = child(block, 'LAYER' + i);
    if (!layer) {
      parts.push('None');
      width = undefined;
    } else if (layer.type === 'gradflow_linear' || layer.type === 'gradflow_dense') {
      const units = child(layer, 'UNITS');
      const size = units ? expr(units) : '8';
      parts.push(width ? `nn.Linear(${width}, ${size})` : `nn.LazyLinear(${size})`);
      if (layer.type === 'gradflow_dense' && i < count - 1) {
        const act = String(layer.fields?.ACTIVATION ?? 'relu') as ActivationName;
        if (Object.hasOwn(ACTIVATIONS, act)) parts.push(activationCode(act));
      }
      // Reusing a computed input (e.g. random integer) would evaluate it twice.
      width = !units || units.type === 'math_number' ? size : undefined;
    } else if (layer.type === 'gradflow_batchnorm' && width) {
      parts.push(`nn.BatchNorm1d(${width})`);
    } else {
      parts.push(networkExpression(layer, expr) ?? expr(layer));
      if (['gradflow_reshape', 'gradflow_flatten', 'variables_get', 'gradflow_component'].includes(layer.type)) width = undefined;
    }
  }
  return parts.length === 0 ? 'nn.Sequential()' : `nn.Sequential(\n    ${parts.join(',\n    ')},\n)`;
}

export function networkExpression(block: AstBlock, expr: Expr): string | undefined {
  if (!block.type.startsWith('gradflow_')) return undefined;
  const key = block.type.slice('gradflow_'.length);
  if (Object.hasOwn(ACTIVATIONS, key)) return activationCode(key as ActivationName);
  if (key.startsWith('optimizer_') && Object.hasOwn(OPTIMIZERS, key.slice(10))) {
    return 'lambda params: ' + optimizerCode(block, expr, 'params');
  }
  if (key.startsWith('loss_') && Object.hasOwn(LOSSES, key.slice(5))) return lossCode(key.slice(5) as LossName);
  switch (key) {
    case 'sequential': return sequential(block, expr);
    case 'linear':
    case 'dense': {
      const units = child(block, 'UNITS');
      const dense = `nn.LazyLinear(${units ? expr(units) : '8'})`;
      const act = String(block.fields?.ACTIVATION ?? 'relu') as ActivationName;
      return key === 'dense' && Object.hasOwn(ACTIVATIONS, act)
        ? `nn.Sequential(${dense}, ${activationCode(act)})` : dense;
    }
    case 'batchnorm': return 'nn.LazyBatchNorm1d()';
    case 'dropout': {
      const rate = child(block, 'RATE');
      return `nn.Dropout(${rate ? expr(rate) : '0.2'})`;
    }
    case 'flatten': return 'nn.Flatten()';
    case 'reshape': {
      const shape = child(block, 'SHAPE');
      const dims = shape?.type === 'text'
        ? JSON.stringify(String(shape.fields?.TEXT ?? '').split(/[,×x\s]+/).filter(Boolean).map(Number))
        : expr(shape);
      // Unflatten alone would change only one axis of an already-shaped sample.
      return `nn.Sequential(nn.Flatten(), nn.Unflatten(1, tuple(${dims})))`;
    }
  }
  return undefined;
}

export function networkCompile(block: AstBlock, expr: Expr, output?: Output): string[] {
  const model = expr(child(block, 'MODEL'));
  const optimizer = child(block, 'OPTIMIZER');
  const loss = child(block, 'LOSS');
  const params = model + '.parameters()';
  const opt = optimizer?.type.startsWith('gradflow_optimizer_')
    ? optimizerCode(optimizer, expr, params) : `${expr(optimizer)}(${params})`;
  const fn = loss?.type.startsWith('gradflow_loss_') && loss.type !== 'gradflow_loss_custom'
    ? lossCode(loss.type.slice('gradflow_loss_'.length) as LossName, output) : expr(loss);
  return [`optimizer = ${opt}`, `loss_fn = ${fn}`];
}
