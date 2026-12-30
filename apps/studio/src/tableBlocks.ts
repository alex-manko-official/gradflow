import * as Blockly from 'blockly';
import type { CategoryDef } from './blocks';

const tableColour = '#416D96';
const prepColour = '#3B827A';
const input = (name: string, check?: string) => ({ type: 'input_value', name, check });
const dropdown = (name: string, options: string[][]) => ({ type: 'field_dropdown', name, options });
const task = () => dropdown('TASK', [['classification', 'classification'], ['regression', 'regression']]);
const format = () => dropdown('FORMAT', [['CSV', 'csv'], ['JSON', 'json'], ['TXT', 'txt']]);
const table = () => input('TABLE', 'Table');
const columns = () => input('COLUMNS');
const selection = ' Enter comma-separated names, a list of names, or * for all columns.';
const fit = ' Optionally connect training data to “fit on” to reuse its statistics on other rows.';

const tableDefs = [
  {
    type: 'eidovel_table_from_rows', message0: 'table from rows %1 columns %2',
    args0: [input('ROWS'), columns()], output: 'Table',
    tooltip: 'Use a list of lists or dictionaries. * uses the dictionary keys or names the columns x1, x2 and so on.',
  },
  {
    type: 'eidovel_table_from_dataset', message0: 'table from dataset %1',
    args0: [input('DATASET', 'Dataset')], output: 'Table',
    tooltip: 'Include the features and a target column with the original class names or numeric targets.',
  },
  {
    type: 'eidovel_table_columns', message0: 'column names of %1', args0: [table()], output: 'Array',
    tooltip: 'Get the column names in their current order.',
  },
  {
    type: 'eidovel_table_rows', message0: 'rows of table %1', args0: [table()], output: 'Array',
    tooltip: 'Get a copy of the rows as a list of lists, without the header.',
  },
  {
    type: 'eidovel_table_column', message0: 'column %1 of %2', args0: [input('COLUMN', 'String'), table()], output: 'Array',
    tooltip: 'Get the values of one named column as a list.',
  },
  {
    type: 'eidovel_table_select', message0: 'select columns %1 from %2', args0: [columns(), table()], output: 'Table',
    tooltip: 'Create a table with just the selected columns, in the order you enter.' + selection,
  },
  {
    type: 'eidovel_dataset_from_table', message0: '%1 dataset from table %2 features %3 target %4',
    args0: [task(), table(), input('FEATURES'), input('TARGET', 'String')], output: 'Dataset',
    tooltip: 'Use * for all columns except the target. For selected features, enter names separated by commas. Encode text features first.',
  },
  {
    type: 'eidovel_dataset_from_lists', message0: '%1 dataset from lists %2 targets %3',
    args0: [task(), input('X'), input('Y')], output: 'Dataset',
    tooltip: 'Connect feature rows and one target per row. Classification accepts class names. Regression keeps numeric targets.',
  },
  {
    type: 'eidovel_parse_data', message0: 'parse %1 text %2', args0: [format(), input('TEXT', 'String')], output: null,
    tooltip: 'Read CSV as a table, JSON as lists, dictionaries or values, and TXT as plain text.',
  },
  {
    type: 'eidovel_format_data', message0: 'format %1 as %2 text', args0: [input('VALUE'), format()], output: 'String',
    tooltip: 'Turn data into text for display or saving. CSV includes column names.',
  },
];

const prepDefs = [
  {
    type: 'eidovel_table_drop_missing', message0: 'drop incomplete rows of %1 check columns %2',
    args0: [table(), columns()], tooltip: 'Remove rows with any blank or null cell in the selected columns.' + selection,
  },
  {
    type: 'eidovel_table_fill_missing', message0: 'fill missing in %1 columns %2 with %3',
    args0: [table(), columns(), input('VALUE')], tooltip: 'Replace blank or null cells with a value.' + selection,
  },
  ...[
    ['mean_missing', 'fill with mean', 'Fill missing cells with each numeric column’s mean.'],
    ['one_hot', 'one-hot encode', 'Replace categories with 0/1 columns. Unknown categories produce zeros.'],
    ['standardize', 'standardize', 'Center numeric columns and divide by their population standard deviation.'],
    ['min_max', 'min-max scale', 'Scale each numeric column using its minimum and maximum. Constant columns become zero.'],
  ].map(([op, label, tip]) => ({
    type: 'eidovel_table_' + op,
    message0: label + ' %1 columns %2 fit on (optional) %3',
    args0: [table(), columns(), input('REFERENCE', 'Table')],
    tooltip: tip + selection + fit,
  })),
];

export const TABLE_CATEGORIES: CategoryDef[] = [
  {
    id: 'tables', label: 'Tables', colour: tableColour, hint: 'CSV, JSON, columns and custom datasets',
    blocks: [...tableDefs.map(def => def.type), 'eidovel_profile','eidovel_correlation','eidovel_join','eidovel_group','eidovel_filter','eidovel_deduplicate','eidovel_compute'],
  },
  {
    id: 'preprocessing', label: 'Preprocessing', colour: prepColour, hint: 'Missing cells, encoding and scaling',
    blocks: [...prepDefs.map(def => def.type),'eidovel_date_part','eidovel_clip','eidovel_encode'],
  },
];

export function defineTableBlocks() {
  const defs = [
    ...tableDefs.map(def => ({ ...def, colour: tableColour })),
    ...prepDefs.map(def => ({ ...def, output: 'Table', colour: prepColour })),
  ];
  Blockly.defineBlocksWithJsonArray(
    defs.filter(def => !Blockly.Blocks[def.type]).map(def => ({ ...def, inputsInline: false })),
  );
}

export function tableShadow(type: string, name: string): Blockly.serialization.blocks.State | undefined {
  const text = (TEXT: string) => ({ type: 'text', fields: { TEXT } });
  if (name === 'TARGET') return text('target');
  if (name === 'COLUMN') return text('x1');
  if (name === 'COLUMNS' || name === 'FEATURES') return text('*');
  if (type === 'eidovel_table_fill_missing' && name === 'VALUE') return { type: 'math_number', fields: { NUM: 0 } };
  if (type === 'eidovel_parse_data' && name === 'TEXT') return text('x1,target');
}
