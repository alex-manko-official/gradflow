/** Migrate format tags, block types and versioned block fields. User text, variable
 * names, block IDs, file contents and arbitrary JSON data must round-trip. */
export function canonicalFormat(value: unknown): unknown {
  return typeof value === 'string' ? value.replace(/^gradflow(?=[.-])/, 'eidovel') : value;
}

/** Upgrade freshly parsed Blockly data, including obscured shadows and statement
 * inputs. Work iteratively so deep, unvalidated imports cannot exhaust the stack. */
export function upgradeBlockTypes(root: unknown): void {
  const pending: unknown[] = [root];
  while (pending.length) {
    const item = pending.pop();
    if (!item || typeof item !== 'object') continue;
    if (Array.isArray(item)) {
      for (const child of item) pending.push(child);
      continue;
    }
    const node = item as Record<string, unknown>;
    if (typeof node.type === 'string' && node.type.startsWith('gradflow_')) {
      node.type = 'eidovel_' + node.type.slice('gradflow_'.length);
    }
    if(node.type==='eidovel_ml_task' && node.fields && typeof node.fields==='object'){
      const fields=node.fields as Record<string,unknown>;
      if(fields.TASK==='Log regression'){
        fields.TASK='Regression';
        fields.TRANSFORM='Log1p';
      }
    }
    if (node.inputs && typeof node.inputs === 'object') {
      for (const input of Object.values(node.inputs)) pending.push(input);
    }
    if (node.next) pending.push(node.next);
    if (node.block) pending.push(node.block);
    if (node.shadow) pending.push(node.shadow);
  }
}

/** An older program may save "line" and then read "line.gradflow.model.json".
 * Exact names take precedence if both variants exist in the file library. */
export function alternateModelName(name: string): string {
  return name.replace(/\.(eidovel|gradflow)(?=\.(model|weights)\.json$)/i,
    (_, brand: string) => brand.toLowerCase() === 'eidovel' ? '.gradflow' : '.eidovel');
}
