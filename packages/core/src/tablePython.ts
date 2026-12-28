import type { AstBlock } from './interpreter';

/** The preview uses pandas for frames and Gradflow helpers for fitted transformations. */
export function tablePython(block: AstBlock, expr: (b: AstBlock | null) => string): string | undefined {
  const child = (key: string): AstBlock | null => {
    const input = block.inputs?.[key];
    if (!input) return null;
    if (Array.isArray(input)) return input[0] ?? null;
    if ('type' in input) return input as AstBlock;
    return (input.block ?? input.shadow ?? null) as AstBlock | null;
  };
  const arg = (key: string, fallback = 'None') => {
    const value = child(key);
    return value ? expr(value) : fallback;
  };
  const columns = (name = 'COLUMNS') => {
    const node = child(name);
    if (!node) return 'None';
    if (node.type !== 'text') return `column_names(${expr(node)})`;
    const value = String(node.fields?.TEXT ?? '');
    return value === '*' ? 'None' : JSON.stringify(value.split(',').map(s => s.trim()));
  };

  const task = block.fields?.TASK === 'regression' ? '"regression"' : '"classification"';
  const format = block.fields?.FORMAT ?? 'csv';
  switch (block.type) {
    case 'gradflow_parse_data':
      if (format === 'txt') return arg('TEXT');
      if (format === 'json') return `json.loads(${arg('TEXT')})`;
      return `pd.read_csv(io.StringIO(${arg('TEXT')}), sep=None, engine="python")`;
    case 'gradflow_format_data':
      if (format === 'txt') return `str(${arg('VALUE')})`;
      if (format === 'json') return `json.dumps(to_records(${arg('VALUE')}), ensure_ascii=False, indent=2)`;
      return `as_table(${arg('VALUE')}).to_csv(index=False)`;
    case 'gradflow_table_from_rows':
      return `table_from_rows(${arg('ROWS')}, columns=${columns()})`;
    case 'gradflow_table_from_dataset':
      return `dataset_to_table(${arg('DATASET')})`;
    case 'gradflow_dataset_from_lists':
      return `dataset_from_lists(${arg('X')}, ${arg('Y')}, task=${task})`;
    case 'gradflow_dataset_from_table':
      return `dataset_from_table(${arg('TABLE')}, features=${columns('FEATURES')}, target=${arg('TARGET', '"target"')}, task=${task})`;
    case 'gradflow_table_columns': return `list(${arg('TABLE')}.columns)`;
    case 'gradflow_table_rows': return `${arg('TABLE')}.values.tolist()`;
    case 'gradflow_table_column': return `${arg('TABLE')}[${arg('COLUMN')}].tolist()`;
    case 'gradflow_table_select': {
      const selected = columns();
      return `${arg('TABLE')}.loc[:, ${selected === 'None' ? ':' : selected}].copy()`;
    }
    case 'gradflow_table_drop_missing': return `${arg('TABLE')}.dropna(subset=${columns()})`;
    case 'gradflow_table_fill_missing':
      return `fill_missing(${arg('TABLE')}, columns=${columns()}, value=${arg('VALUE', '0')})`;
    case 'gradflow_table_mean_missing':
    case 'gradflow_table_one_hot':
    case 'gradflow_table_standardize':
    case 'gradflow_table_min_max': {
      const fn = block.type === 'gradflow_table_mean_missing' ? 'fill_with_mean' : block.type.slice('gradflow_table_'.length);
      const ref = child('REFERENCE');
      const fit = ref ? `, fit_on=${expr(ref)}` : '';
      return `${fn}(${arg('TABLE')}, columns=${columns()}${fit})`;
    }
  }
}
