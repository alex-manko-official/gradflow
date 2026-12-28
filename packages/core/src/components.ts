import type { AstBlock } from './interpreter';
import {
  GradflowError, isLayerGroup, isLayerSpec, toNumber,
  type LayerGroup, type LayerSpec, type Model, type Value,
} from './ir';

export function componentDefinitions(top: AstBlock[]) {
  const definitions = new Map<string, AstBlock>();
  for (const def of top) {
    if (def.type !== 'gradflow_component_define') continue;
    const name = String(def.fields?.NAME ?? '').trim();
    if (!name) throw new GradflowError('Give this component a name.', { blockId: def.id });
    if (definitions.has(name)) throw new GradflowError(`Two components are named "${name}". Rename one.`, { blockId: def.id });
    definitions.set(name, def);
  }
  return definitions;
}

/** One expansion frame. Width reads in child expressions resolve to the innermost frame. */
export class ComponentFrame {
  readonly value: LayerGroup;
  readonly width: number;
  readonly count: number;
  constructor(readonly definition: AstBlock, readonly call: AstBlock, width: Value) {
    this.width = toNumber(width, call.id, 'component width');
    if (!Number.isSafeInteger(this.width) || this.width < 1 || this.width > 4096) {
      throw new GradflowError('Use a whole component width from 1 to 4,096.', { blockId: call.id });
    }
    const name = String(definition.fields?.NAME).trim();
    this.count = Number(definition.fields?.COUNT ?? definition.extraState?.count ?? 2);
    if (!Number.isSafeInteger(this.count) || this.count < 1 || this.count > 64) {
      throw new GradflowError('A component needs 1–64 slots.', { blockId: definition.id });
    }
    this.value = { kind: 'component', name, layers: [], layerIds: [], weightGroups: [] };
  }

  append(value: Value, slot: number, blockId: string): void {
    const group = this.value;
    const add = (layer: LayerSpec, id: string, key: string | null) => {
      if (group.layers.length >= 256) {
        throw new GradflowError('A component can expand to at most 256 layers.', { blockId: this.call.id });
      }
      // Explicitly shared inner components keep their identity when nested.
      const shared = this.call.fields?.WEIGHTS === 'shared' ? JSON.stringify([group.name, group.layers.length]) : null;
      group.weightGroups.push(key ?? shared);
      group.layerIds.push(id);
      group.layers.push(layer);
    };
    if (isLayerGroup(value)) {
      value.layers.forEach((layer, i) => add(layer, value.layerIds[i], value.weightGroups[i]));
    } else if (isLayerSpec(value)) {
      add(value, blockId, null);
    } else {
      throw new GradflowError(`Connect a layer in slot ${slot + 1} of "${group.name}".`, { blockId });
    }
  }
}

/** Encode ties by first use. Files compare topology independently of component names. */
export function weightLinks(model: Model): (number | null)[] | undefined {
  if (!model.weightGroups?.some(Boolean)) return;
  const first = new Map<string, number>();
  return model.layers.map((_, i) => {
    const key = model.weightGroups?.[i];
    if (!key) return null;
    if (!first.has(key)) first.set(key, i);
    return first.get(key)!;
  });
}

/** A reused module must receive the same input signature at every call. */
export function checkWeightLink(
  links: (number | null)[] | undefined, index: number, layers: LayerSpec[],
  inputs: number[][][], blockId?: string,
): number | undefined {
  const from = links?.[index];
  if (from == null || from === index) return;
  if (JSON.stringify(layers[from]) !== JSON.stringify(layers[index]) ||
      JSON.stringify(inputs[from]) !== JSON.stringify(inputs[index])) {
    throw new GradflowError(`Layers ${from + 1} and ${index + 1} cannot share weights.`, {
      blockId, hint: 'Use the same layer settings, width and input shape, or select separate weights.',
    });
  }
  return from;
}
