import { pickBlock, type AstBlock } from './interpreter';

const symbols: Record<string, string> = { mul: '*', div: '/', sub: '-', add: '+' };
const functions: Record<string, string> = {
  square: 'torch.square', sqrt: 'torch.sqrt', neg: 'torch.neg', abs: 'torch.abs', exp: 'torch.exp', log: 'torch.log',
  tanh: 'torch.tanh', sigmoid: 'torch.sigmoid', relu: 'torch.relu', softplus: 'torch.nn.functional.softplus',
  sin: 'torch.sin', cos: 'torch.cos',
};
export function manualPython(b: AstBlock, expr: (child: AstBlock | null) => string): string | undefined {
  const arg = (key: string, fallback = 'None') => {
    const child = pickBlock(b.inputs?.[key]);
    return child ? expr(child) : fallback;
  };
  const model = () => arg('MODEL');
  const index = () => '(' + arg('INDEX', '1') + ' - 1)';
  const param = () => 'list(' + model() + '.parameters())[' + index() + ']';
  const op = String(b.fields?.OP ?? '');
  switch (b.type) {
    case 'eidovel_formula_arg': {
      const term = String(b.fields?.ARG ?? 'x');
      return ['x','pred','target','weight','grad','state','lr','step'].includes(term) ? term : 'None';
    }
    case 'eidovel_formula_binary': return Object.hasOwn(symbols, op)
      ? '(' + arg('A') + ' ' + symbols[op] + ' ' + arg('B') + ')'
      : 'torch.' + (op === 'min' ? 'minimum' : 'maximum') + '(' + arg('A') + ', ' + arg('B') + ')';
    case 'eidovel_formula_unary':
      return (Object.hasOwn(functions, op) ? functions[op] : 'torch.square') + '(' + arg('A') + ')';
    case 'eidovel_formula_at': return (b.fields?.MODE === 'grad' ? 'elementwise_grad' : 'evaluate_at') +
      '(lambda x: ' + arg('FORMULA') + ', ' + arg('X') + ')';
    case 'eidovel_loss_custom': return 'lambda pred, target: (' + arg('FORMULA') + ').mean()';
    case 'eidovel_parameter_count': return 'len(list(' + model() + '.parameters()))';
    case 'eidovel_parameter':
      if (b.fields?.KEY === 'name') return 'list(' + model() + '.named_parameters())[' + index() + '][0]';
      if (b.fields?.KEY === 'state') return 'parameter_state(' + param() + ')';
      return param() + (b.fields?.KEY === 'gradient' ? '.grad' : '') + '.detach().clone()';
    case 'eidovel_set_parameter': return 'with torch.no_grad():\n    ' + param() + '.copy_(' + arg('VALUE') + ')';
    case 'eidovel_batch_loss': return 'batch_loss.item()';
    case 'eidovel_backward': return model() + '.train()\noptimizer.zero_grad(set_to_none=True)\n' +
      'batch_pred = ' + model() + '(*as_inputs(' + arg('X') + '))\n' +
      'batch_loss = loss_fn(batch_pred, align_target(' + arg('Y') + ', batch_pred))\nbatch_loss.backward()';
    case 'eidovel_zero_grad': return 'optimizer.zero_grad(set_to_none=True)';
    case 'eidovel_optimizer_step': return 'optimizer.step()\noptimizer.zero_grad(set_to_none=True)';
    case 'eidovel_formula_step': return 'lr = ' + arg('LR','0.01') + '\nwith torch.no_grad():\n' +
      '    for weight in ' + model() + '.parameters():\n        grad = weight.grad\n' +
      '        state, step = optimizer_state(weight)\n        state = ' + arg('STATE','0') + '\n' +
      '        weight.copy_(' + arg('UPDATE') + ')\n        save_optimizer_state(weight, state, step + 1)\n' +
      'optimizer.zero_grad(set_to_none=True)';
    case 'eidovel_sequence_lengths': return 'torch.tensor([len(row) for row in ' + arg('ROWS') + '])';
    case 'eidovel_pad_sequences': return 'pad_sequences(' + arg('ROWS') + ', width=' + arg('WIDTH','0') + ' or None)';
    case 'eidovel_sequence_mask': return 'sequence_mask(' + arg('ROWS') + ', width=' + arg('WIDTH','0') + ' or None)';
  }
}
