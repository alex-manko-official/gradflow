import * as Blockly from 'blockly';

// Shared by Blockly, the canvas charts and the example illustrations.
export const COLORS = {
  paper: '#F6F8FC',
  paperDeep: '#EEF1F7',
  ink: '#141C2C',
  inkSoft: '#49566C',
  rule: '#DCE1EB',
  accent: '#2455DC',
  accentSoft: '#EAF0FF',
  red: '#B12E46',
  events: '#AB4C10',
  control: '#9B451D',
  operators: '#1C7254',
  data: '#0A7079',
  dataset: '#205DA8',
  model: '#5144B8',
  training: '#A23165',
  evaluate: '#076C87',
  output: '#42516B',
  value: '#516481',
  layer: '#644AB5',
  text: '#286C44',
  lists: '#9A4935',
} as const;

/** Returns the Blockly Theme object; pass it to Blockly.inject({ theme }). */
export function defineTheme(): Blockly.Theme {
  return Blockly.Theme.defineTheme('gradflow', {
    name: 'gradflow',
    base: Blockly.Themes.Classic,
    blockStyles: {
      gradflow_start: { colourPrimary: COLORS.events, hat: 'cap' },
    },
    componentStyles: {
      workspaceBackgroundColour: COLORS.paper,
      toolboxBackgroundColour: '#FFFFFF',
      toolboxForegroundColour: COLORS.ink,
      flyoutBackgroundColour: '#FFFFFF',
      flyoutForegroundColour: COLORS.ink,
      flyoutOpacity: 1,
      scrollbarColour: '#A4B1C6',
      scrollbarOpacity: 0.7,
      insertionMarkerColour: COLORS.ink,
      insertionMarkerOpacity: 0.35,
      cursorColour: COLORS.ink,
      selectedGlowColour: COLORS.accent,
      selectedGlowOpacity: 0.25,
    },
    fontStyle: {
      family: '"IBM Plex Sans", system-ui, sans-serif',
      weight: '500',
      size: 13,
    },
  });
}
