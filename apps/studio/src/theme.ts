/**
 * Gradflow Blockly theme — "field notebook": warm cream paper, ink, muted
 * category colours. Loaded as a Blockly Theme and applied via themeManager.
 */
import * as Blockly from 'blockly';

export const COLORS = {
  paper: '#F8F5EF',
  paperDeep: '#F1ECE2',
  ink: '#1F1B16',
  inkSoft: '#5C554A',
  rule: '#D9D1C2',
  accent: '#2F6F4E',
  accentSoft: '#E4EFE7',
  red: '#A33B2B',
  events: '#C79A2E',
  control: '#C8743C',
  operators: '#5C9A56',
  data: '#3F8F8C',
  dataset: '#3E6FA8',
  model: '#7A5AA6',
  training: '#B8537E',
  evaluate: '#2E7EA6',
  output: '#6B6558',
  value: '#8A8171',
  layer: '#8C6BB8',
  text: '#5E8C61',
  lists: '#B0603A',
} as const;

/** Returns the Blockly Theme object; pass it to Blockly.inject({ theme }). */
export function defineTheme(): Blockly.Theme {
  return Blockly.Theme.defineTheme('gradflow', {
    name: 'gradflow',
    base: Blockly.Themes.Classic,
    componentStyles: {
      workspaceBackgroundColour: COLORS.paper,
      toolboxBackgroundColour: COLORS.paperDeep,
      toolboxForegroundColour: COLORS.ink,
      flyoutBackgroundColour: '#FBF9F4',
      flyoutForegroundColour: COLORS.ink,
      flyoutOpacity: 1,
      scrollbarColour: '#B9AF9C',
      scrollbarOpacity: 0.7,
      insertionMarkerColour: COLORS.ink,
      insertionMarkerOpacity: 0.35,
      cursorColour: COLORS.ink,
      selectedGlowColour: COLORS.accent,
      selectedGlowOpacity: 0.25,
    },
    fontStyle: {
      family: '"Space Grotesk", system-ui, sans-serif',
      weight: '500',
      size: 12,
    },
  });
}
