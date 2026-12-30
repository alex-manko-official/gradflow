import { memo } from 'react';
import { createPortal } from 'react-dom';
import type { WorkspaceSvg } from 'blockly';
import {
  Activity, ArrowLeftRight, Axis3D, Blocks, BookOpen, Box, Boxes, Braces, BrainCircuit,
  Calculator, ChartNoAxesCombined, CircleGauge, Component, Cpu, Database, Eye, Filter,
  Fingerprint, Flag, Focus, Folder, FunctionSquare, GitBranch, Grid2X2, Grid3X3,
  Image, Layers, List, ListRestart, Network, Pi, Repeat2, Scan, Scaling, Shapes, Sigma, SlidersHorizontal,
  Split, TableProperties, Target, TextCursorInput, Type, Variable, WandSparkles, Workflow,
  type LucideIcon,
} from 'lucide-react';
import { CATEGORIES } from './blocks';

const icons: Record<string, LucideIcon> = {
  'comp-data':Database, 'comp-prepare':Filter,'comp-split':Split,'comp-estimators':Boxes,
  'comp-train':BrainCircuit,'comp-scores':CircleGauge,'comp-output':TableProperties,
  events: Flag, io: ArrowLeftRight, variables: Variable, control: GitBranch, operators: Split,
  math: Calculator, text: Type, lists: List, dictionaries: Braces, functions: FunctionSquare,
  files: Folder, data: Database, tables: TableProperties, preprocessing: Filter,
  images: Image, augmentation: WandSparkles, tensors: Box, 'tensor-shapes': Scaling,
  'tensor-math': Sigma, graph: Workflow, model: Network, layers: Layers, activations: Activity,
  optimizers: SlidersHorizontal, losses: Target, components: Component, modules: Boxes, shelf: BookOpen,
  convolution: Grid3X3, 'text-data': TextCursorInput, recurrent: Repeat2, attention: Focus,
  'graph-math': Pi, vision: Scan, tokens: Grid2X2, spatial: Axis3D, workshop: Shapes,
  objectives: Fingerprint, formulas: FunctionSquare, 'manual-training': Cpu,
  training: BrainCircuit, evaluation: CircleGauge, fit: ListRestart, inspect: Eye, visuals: ChartNoAxesCombined,
};

// Blockly owns the category rows, selection, scrolling and keyboard navigation.
export default memo(function CategoryIcons({ workspace }: { workspace: WorkspaceSvg }) {
  const root = workspace.getInjectionDiv();
  return <>{CATEGORIES.map(({id, colour}) => {
    const target = root.querySelector('.gf-cat-' + id);
    const Icon = icons[id] ?? Blocks;
    return target && createPortal(<Icon size={17} color={colour} aria-hidden/>, target, id);
  })}</>;
});
