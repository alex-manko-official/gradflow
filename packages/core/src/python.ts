/**
 * Eidovel → PyTorch preview.
 *
 * Reads a Blockly workspace AST and writes the equivalent PyTorch-style script.
 * It is a *reading aid*: same blocks, same order, real library names, so a learner
 * can see that the blocks are not a toy. Shapes are inferred only loosely.
 */
import type { AstBlock, AstShadow, WorkspaceState } from './interpreter';
import { pickBlock } from './interpreter';
import { arity, pairCount } from './language';
import { networkCompile, networkExpression } from './networkPython';
import { sequentialCount } from './network';
import { workshopPython } from './workshop';
import { advancedPython } from './advancedLayers';
import { manualPython } from './manualPython';
import { imagePython } from './images';
import { visualPython } from './visuals';
import { composerPython, optionPython } from './composerPython';
import { tensorPython } from './tensorOps';
import { isDataOp } from './dataOps';
import { studySettings } from './studyBlocks';
import { tablePython } from './tablePython';
import { extensions, fileKind, outputFileName, type FileKind } from './files';

class PyEmitter {
  private readonly plans = new Set<string>();
  private readonly graphModels = new Set<string>();
  private readonly imports = new Set<string>();
  private readonly body: string[] = [];
  private indent = 0;
  /** Blockly serialises variable fields as {id}; map them back to names. */
  private readonly varNames: Map<string, string>;
  private defaultModelName = 'model';
  private readonly outputs = new Map<string, string>();
  private readonly objectives = new Map<string, string>();
  private readonly datasetTasks = new Map<string, 'classification' | 'regression'>();
  private readonly loadedModels = new Set<string>();

  constructor(private readonly state: WorkspaceState) {
    this.varNames = new Map((state.variables ?? []).map((v) => [v.id, v.name]));
  }

  generate(): string {
    const hat = (this.state.blocks?.blocks ?? []).find((b) => b.type === 'eidovel_when_clicked');
    if (!hat) {
      return '# No "when ▶ clicked" block found.\n# Drag it from Events and connect your program under it.';
    }
    for (const def of this.state.blocks?.blocks ?? []) {
      if (def.type !== 'eidovel_component_define') continue;
      this.imports.add('nn');
      const name = this.componentName(def);
      this.line(`def ${name}(width=8, shared=False, _instances={}):`);
      this.indent++;
      this.line('if shared and "module" in _instances: return _instances["module"]');
      const body = networkExpression({ ...def, type: 'eidovel_sequential' }, child => this.expr(child)) ?? 'nn.Sequential()';
      this.line('module = ' + body.replaceAll('\n', '\n    '));
      this.line('if shared: _instances["module"] = module');
      this.line('return module');
      this.indent--;
      this.line('');
    }
    for (const def of this.state.blocks?.blocks ?? []) {
      if (def.type !== 'eidovel_module_define') continue;
      this.imports.add('helpers');
      const width = Number(def.fields?.DEFAULT_WIDTH ?? 8);
      this.line('@graph_module');
      this.line('def ' + this.moduleName(def) + '(*_ports, width=' + width + ', settings=None):');
      this.indent++;
      this.line('_width = width or _ports[0].shape[-1]');
      this.line('_settings = settings or {}');
      for (let local = pickBlock(def.inputs?.BODY); local; local = local.next?.block ?? null) {
        const target = this.varField(local.fields?.[local.type === 'eidovel_set' ? 'NAME' : 'VAR'], 'x');
        this.line(target + ' = ' + this.expr(pickBlock(local.inputs?.VALUE)));
      }
      this.line('return ' + this.expr(pickBlock(def.inputs?.RESULT)));
      this.indent--;
      this.line('');
    }
    for (const def of this.state.blocks?.blocks ?? []) {
      if (def.type !== 'eidovel_define') continue;
      const name = this.varName(String(def.fields?.NAME ?? 'compute').trim());
      const args = Array.from({ length: arity(def) }, (_, i) => this.varField(def.fields?.[`ARG${i}`], `arg${i + 1}`));
      this.suite(`def ${name}(${args.join(', ')}):`, pickBlock(def.inputs?.DO));
      this.line('');
    }
    this.stmtChain(hat.next?.block);
    return this.render();
  }

  private render(): string {
    const importLines: string[] = [];
    for (const module of ['math', 'random', 'time', 'json', 'io']) {
      if (this.imports.has(module)) importLines.push(`import ${module}`);
    }
    if (this.imports.has('Path')) importLines.push('from pathlib import Path');
    if (this.imports.has('pd')) importLines.push('import pandas as pd');
    if (this.imports.has('torch')) importLines.push('import torch');
    if (this.imports.has('nn')) importLines.push('import torch.nn as nn');
    if (this.imports.has('optim')) importLines.push('import torch.optim as optim');
    if (this.imports.has('plt')) importLines.push('import matplotlib.pyplot as plt');
    if (this.imports.has('data')) importLines.push('from torch.utils.data import DataLoader, TensorDataset');

    const head = [
      '# PyTorch preview — generated by Eidovel',
      '# Same blocks, same order. Names like load_dataset / split are Eidovel helpers.',
    ];
    if (this.imports.has('helpers')) head.push('# Functional graphs, image transforms and training callbacks use Eidovel helpers.');
    const chunks = [head.join('\n')];
    if (this.imports.has('model_io')) {
      head.push('# Eidovel model helpers translate JSON weights and layer settings to PyTorch.');
      chunks[0] = head.join('\n');
    }
    if (importLines.length) chunks.push(importLines.join('\n'));
    if (this.imports.has('eidovel_type')) {
      chunks.push('def eidovel_type(value):\n' +
        '    types = {int: "integer", float: "number", str: "text", bool: "boolean", dict: "dictionary", type(None): "null"}\n' +
        (this.imports.has('pd') ? '    types[pd.DataFrame] = "table"\n' : '') +
        '    return types.get(type(value), type(value).__name__.lower())');
    }
    if (this.imports.has('read_data_file')) {
      chunks.push(`def read_data_file(filename):
    path = Path(filename)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, sep=None, engine="python")
    text = path.read_text(encoding="utf-8-sig")
    return json.loads(text) if path.suffix.lower() == ".json" else text`);
    }
    if (this.imports.has('parse_list')) {
      chunks.push(`def parse_list(text):
    text = text.strip()
    if text.startswith("["):
        return json.loads(text)
    parts = text.split(",") if "," in text else text.split()
    result = []
    for part in parts:
        try:
            result.append(float(part))
        except ValueError:
            result.append(part.strip())
    return result`);
    }
    chunks.push(this.body.join('\n'));
    return chunks.join('\n\n') + '\n';
  }

  private line(text: string): void {
    this.body.push('    '.repeat(this.indent) + text);
  }

  private componentName(block: AstBlock) {
    return 'component_' + this.varName(String(block.fields?.NAME ?? 'Feature block').trim());
  }

  private moduleName(block: AstBlock) {
    return 'module_' + this.varName(String(block.fields?.NAME ?? 'Residual').trim());
  }

  private varName(name: string): string {
    const clean = name.replace(/[^\p{ID_Continue}]/gu, '_');
    const reserved = /^(False|None|True|and|as|assert|async|await|break|class|continue|def|del|elif|else|except|finally|for|from|global|if|import|in|is|lambda|nonlocal|not|or|pass|raise|return|try|while|with|yield)$/;
    return /^[\p{ID_Start}_]/u.test(clean) && !reserved.test(clean) ? clean : `v_${clean}`;
  }

  /** Variable field may be an id (or {id}) — always return a plain Python identifier. */
  private varField(raw: unknown, fallback: string): string {
    let name: string;
    if (raw && typeof raw === 'object' && 'id' in (raw as object)) {
      const vid = String((raw as { id: unknown }).id);
      name = this.varNames.get(vid) ?? vid;
    } else {
      const s = String(raw ?? fallback);
      name = this.varNames.get(s) ?? s;
    }
    return this.varName(name);
  }

  private stmtChain(first: AstBlock | null | undefined): void {
    let block: AstBlock | null | undefined = first;
    while (block) {
      this.stmt(block);
      block = block.next?.block;
    }
  }

  private suite(header: string, first: AstBlock | null): void {
    this.line(header);
    this.indent++;
    const start = this.body.length;
    this.stmtChain(first);
    if (this.body.length === start) this.line('pass');
    this.indent--;
  }

  private call(block: AstBlock): string {
    const name = this.varName(String(block.fields?.NAME ?? 'compute').trim());
    const args = Array.from({ length: arity(block) }, (_, i) => this.expr(pickBlock(block.inputs?.[`ARG${i}`])));
    return `${name}(${args.join(', ')})`;
  }

  /** Track static task information through variables, shuffles and train/test splits.
   * Unknown labels keep their original dtype until the loss receives them. */
  private datasetTask(node: AstBlock | null): 'classification' | 'regression' | undefined {
    if (!node) return;
    switch (node.type) {
      case 'eidovel_dataset': return 'classification';
      case 'eidovel_dataset_from_table':
      case 'eidovel_dataset_from_lists':
        return node.fields?.TASK === 'regression' ? 'regression' : 'classification';
      case 'variables_get': return this.datasetTasks.get(this.varField(node.fields?.VAR, 'x'));
      case 'eidovel_shuffle':
      case 'eidovel_split': return this.datasetTask(pickBlock(node.inputs?.DATASET));
      case 'eidovel_split_part': return this.datasetTask(pickBlock(node.inputs?.SPLIT));
    }
  }

  private fileStatement(block: AstBlock): void {
    const node = (name: string) => pickBlock(block.inputs?.[name]);
    const file = node('FILE');
    const literal = file?.type === 'text' ? String(file.fields?.TEXT ?? '').trim() : undefined;
    const path = file && literal !== '' ? this.expr(file) : 'input("Filename: ")';
    const output = (kind: FileKind) => {
      const ext = extensions[kind];
      if (literal === undefined) return `with_extension(${path}, ${JSON.stringify(ext)})`;
      return JSON.stringify(outputFileName(literal, kind));
    };
    const format = block.fields?.FORMAT;
    if (block.type === 'eidovel_read_file') {
      const name = this.varField(block.fields?.NAME, 'data');
      this.datasetTasks.delete(name);
      const kind = !format || format === 'auto' ? fileKind(literal ?? '') : format;
      if (kind === 'csv') {
        this.imports.add('pd');
        return this.line(`${name} = pd.read_csv(${path}, sep=None, engine="python")`);
      }
      this.imports.add('Path');
      const text = `Path(${path}).read_text(encoding="utf-8-sig")`;
      if (kind === 'txt') return this.line(`${name} = ${text}`);
      this.imports.add('json');
      if (kind === 'json') return this.line(`${name} = json.loads(${text})`);
      this.imports.add('pd');
      this.imports.add('read_data_file');
      return this.line(`${name} = read_data_file(${path})`);
    }
    if (block.type === 'eidovel_write_file') {
      const value = this.expr(node('VALUE'));
      if (format !== 'txt' && format !== 'json') {
        this.imports.add('pd');
        return this.line(`as_table(${value}).to_csv(${output('csv')}, index=False)`);
      }
      this.imports.add('Path');
      if (format === 'json') this.imports.add('json');
      const text = format === 'txt' ? `str(${value})` : `json.dumps(to_records(${value}), ensure_ascii=False, indent=2)`;
      return this.line(`Path(${output(format)}).write_text(${text}, encoding="utf-8")`);
    }

    // These are Eidovel JSON files. torch.load would expect a different format.
    this.imports.add('model_io');
    this.imports.add('torch');
    if (block.type === 'eidovel_load_model') {
      const name = this.varField(block.fields?.NAME, 'model');
      this.defaultModelName = name;
      this.outputs.delete(name);
      this.objectives.delete(name);
      this.loadedModels.add(name);
      return this.line(`${name} = load_eidovel_model(${path}).eval()`);
    }
    const model = this.expr(node('MODEL'));
    if (block.type === 'eidovel_save_model') return this.line(`save_eidovel_model(${model}, ${output('model')})`);
    if (block.type === 'eidovel_save_weights') return this.line(`save_eidovel_weights(${model}.state_dict(), ${output('weights')})`);
    this.line(`${model}.load_state_dict(load_eidovel_weights(${path}))`);
    this.line(`${model}.eval()`);
  }

  private stmt(block: AstBlock): void {
    const field = (n: string, d = '') => String(block.fields?.[n] ?? d);
    const inp = (n: string) => pickBlock(block.inputs?.[n]);
    const manual = manualPython(block, child => this.expr(child));
    if (manual !== undefined) {
      this.imports.add('helpers');
      this.imports.add('torch');
      manual.split('\n').forEach(line => this.line(line));
      return;
    }
    const chart = visualPython(block, child => this.expr(child));
    if (chart !== undefined) {
      this.imports.add('plt');
      chart.split('\n').forEach(line => this.line(line));
      return;
    }
    if (block.type.startsWith('eidovel_fit_')) {
      this.imports.add('optim');
      this.imports.add('helpers');
      const name = this.blockVar(inp('MODEL')) ?? this.defaultModelName;
      const options = name + '_options';
      if (!this.plans.has(name)) this.line(options + ' = {}');
      this.plans.add(name);
      this.line(optionPython(block, child => this.expr(child), options));
      return;
    }
    switch (block.type) {
      case 'eidovel_cross_validate': {
        const pred=this.varField(block.fields?.PRED,'predictions'),oof=this.varField(block.fields?.OOF,'validation');
        this.line('# Download an executable notebook or script from Data.');
        return this.line(pred+', '+oof+' = cross_validate('+this.expr(inp('TRAIN'))+', '+this.expr(inp('TEST'))+
          ', template='+(inp('SAMPLE') ? this.expr(inp('SAMPLE')) : 'None')+', settings='+JSON.stringify(studySettings(block))+')');
      }
      case 'eidovel_read_file':
      case 'eidovel_write_file':
      case 'eidovel_load_model':
      case 'eidovel_save_model':
      case 'eidovel_load_weights':
      case 'eidovel_save_weights':
        return this.fileStatement(block);
      case 'eidovel_ask': {
        const name = this.varField(block.fields?.NAME, 'answer');
        const prompt = this.expr(inp('PROMPT'));
        const read = `input(${prompt})`;
        const type = field('TYPE', 'text');
        if (type === 'list') {
          this.imports.add('json');
          this.imports.add('parse_list');
        }
        const answer = type === 'integer' ? `int(${read})`
          : type === 'number' ? `float(${read})`
          : type === 'boolean' ? `${read}.strip().lower() in ("yes", "true", "1", "y")`
          : type === 'list' ? `parse_list(${read})`
          : read;
        this.line(`${name} = ${answer}`);
        break;
      }
      case 'eidovel_clear_terminal':
        this.line('print("\\033[2J\\033[H", end="")');
        break;
      case 'eidovel_show':
      case 'eidovel_print': {
        this.line(`print(${this.expr(inp('VALUE'))})`);
        break;
      }
      case 'eidovel_set': {
        const name = this.varField(block.fields?.['NAME'], 'x');
        const valueChild = inp('VALUE');
        const task = this.datasetTask(valueChild);
        if (task) this.datasetTasks.set(name, task);
        else this.datasetTasks.delete(name);
        this.loadedModels.delete(name);
        if (valueChild?.type === 'eidovel_graph_model') {
          this.defaultModelName = name;
          this.graphModels.add(name);
        } else this.graphModels.delete(name);
        if (valueChild?.type === 'eidovel_sequential') {
          const last = pickBlock(valueChild.inputs?.['LAYER' + (sequentialCount(valueChild) - 1)]);
          this.outputs.set(name, last?.type ?? '');
          this.defaultModelName = name;
        }
        if (valueChild?.type === 'eidovel_new_model') {
          this.imports.add('nn');
          this.outputs.delete(name);
          this.defaultModelName = name;
          this.line(`${name} = nn.Sequential()`);
          break;
        }
        this.line(`${name} = ${this.expr(valueChild)}`);
        break;
      }
      case 'eidovel_change': {
        const name = this.varField(block.fields?.['NAME'], 'x');
        this.line(`${name} += ${this.expr(inp('VALUE'))}`);
        break;
      }
      case 'eidovel_call_stmt':
        return this.line(this.call(block));
      case 'eidovel_return':
        return this.line(`return ${this.expr(inp('VALUE'))}`);
      case 'eidovel_wait':
        this.imports.add('time');
        return this.line(`time.sleep(${this.expr(inp('SECONDS'))})`);
      case 'eidovel_repeat':
        return this.suite(`for _ in range(${this.expr(inp('TIMES'))}):`, inp('DO'));
      case 'eidovel_if':
        this.suite(`if ${this.expr(inp('COND'))}:`, inp('DO'));
        if (inp('ELSE')) this.suite('else:', inp('ELSE'));
        break;
      case 'controls_if': {
        let i = 0;
        do {
          this.suite(`${i ? 'elif' : 'if'} ${this.expr(inp(`IF${i}`))}:`, inp(`DO${i}`));
          i++;
        } while (inp(`IF${i}`));
        if (inp('ELSE')) this.suite('else:', inp('ELSE'));
        break;
      }
      case 'eidovel_forever':
        return this.suite('while True:', inp('DO'));
      case 'eidovel_while':
      case 'eidovel_until':
        return this.suite(`while ${block.type === 'eidovel_until' ? 'not ' : ''}${this.expr(inp('COND'))}:`, inp('DO'));
      case 'eidovel_for': {
        const name = this.varField(block.fields?.VAR, 'i');
        const step = inp('STEP') ? this.expr(inp('STEP')) : '1';
        const offset = Number.isFinite(Number(step)) ? Number(step) > 0 ? '+ 1' : '- 1' : '+ (1 if _step > 0 else -1)';
        const dynamic = !Number.isFinite(Number(step));
        if (dynamic) this.line(`_step = ${step}`);
        return this.suite(`for ${name} in range(${this.expr(inp('FROM'))}, ${this.expr(inp('TO'))} ${offset}, ${dynamic ? '_step' : step}):`, inp('DO'));
      }
      case 'eidovel_for_each':
        return this.suite(`for ${this.varField(block.fields?.VAR, 'item')} in list(${this.expr(inp('LIST'))}):`, inp('DO'));
      case 'eidovel_for_dict': {
        const key = this.varField(block.fields?.KEY, 'key');
        const value = this.varField(block.fields?.VAR, 'value');
        return this.suite(`for ${key}, ${value} in list(${this.expr(inp('DICT'))}.items()):`, inp('DO'));
      }
      case 'eidovel_break': return this.line('break');
      case 'eidovel_continue': return this.line('continue');
      case 'eidovel_stop': return this.line('raise SystemExit');
      case 'eidovel_dict_set':
        return this.line(`${this.expr(inp('DICT'))}[str(${this.expr(inp('KEY'))})] = ${this.expr(inp('VALUE'))}`);
      case 'eidovel_dict_remove':
        return this.line(`${this.expr(inp('DICT'))}.pop(str(${this.expr(inp('KEY'))}), None)`);
      case 'eidovel_list_append':
        return this.line(`${this.expr(inp('LIST'))}.append(${this.expr(inp('VALUE'))})`);
      case 'eidovel_list_insert':
        return this.line(`${this.expr(inp('LIST'))}.insert(${this.expr(inp('INDEX'))} - 1, ${this.expr(inp('VALUE'))})`);
      case 'eidovel_list_remove':
        return this.line(`${this.expr(inp('LIST'))}.pop(${this.expr(inp('INDEX'))} - 1)`);
      case 'eidovel_list_replace':
        return this.line(`${this.expr(inp('LIST'))}[${this.expr(inp('INDEX'))} - 1] = ${this.expr(inp('VALUE'))}`);
      case 'eidovel_list_sort':
        return this.line(`${this.expr(inp('LIST'))}.sort(${field('ORDER') === 'DESC' ? 'reverse=True' : ''})`);
      case 'eidovel_list_reverse':
        return this.line(`${this.expr(inp('LIST'))}.reverse()`);
      case 'eidovel_add_layer': {
        const modelName = this.blockVar(inp('MODEL')) ?? this.defaultModelName;
        const layer = inp('LAYER');
        this.outputs.set(modelName, layer?.type ?? '');
        this.line(`${modelName}.append(${this.expr(layer)})`);
        break;
      }
      case 'eidovel_compile_network': {
        const modelName = this.blockVar(inp('MODEL')) ?? this.defaultModelName;
        const output = this.outputs.get(modelName);
        this.objectives.set(modelName, inp('LOSS')?.type.replace('eidovel_loss_', '') ?? '');
        this.imports.add('nn');
        this.imports.add('optim');
        const activation = output === 'eidovel_softmax' ? 'softmax' : output === 'eidovel_sigmoid' ? 'sigmoid' : undefined;
        for (const line of networkCompile(block, b => this.expr(b), activation)) this.line(line);
        break;
      }
      case 'eidovel_compile': {
        const modelName = this.blockVar(inp('MODEL')) ?? this.defaultModelName;
        this.objectives.set(modelName, field('LOSS', 'crossentropy'));
        this.emitCompile(block, modelName);
        break;
      }
      case 'eidovel_train_loader': {
        this.imports.add('helpers');
        const modelName = this.blockVar(inp('MODEL')) ?? this.defaultModelName;
        const options = this.plans.has(modelName) ? ', **' + modelName + '_options' : '';
        this.line('report = fit_loader(' + modelName + ', ' + this.expr(inp('LOADER')) +
          ', epochs=' + this.expr(inp('EPOCHS')) + ', resume=' + (block.fields?.MODE === 'resume' ? 'True' : 'False') + options + ')');
        this.line('losses, accuracies = report["loss"], report["acc"]');
        break;
      }
      case 'eidovel_resume':
      case 'eidovel_train':
        this.emitTrain(block);
        break;
      case 'eidovel_plot':
        this.line('# in Eidovel the loss curve is drawn live in the Visuals tab');
        this.imports.add('plt');
        this.line('plt.plot(losses)');
        this.line('plt.show()');
        break;
      case 'eidovel_show_probs': {
        const modelName = this.blockVar(inp('MODEL')) ?? this.defaultModelName;
        const x = this.expr(inp('X'));
        this.line(`probs = ${this.predict(modelName, x)}`);
        this.line('print(probs[:5])');
        break;
      }
      case 'eidovel_clear_visuals':
        this.imports.add('plt');
        this.line('plt.close("all")');
        break;
      default:
        this.line(`# (block "${block.type}" has no Python preview yet)`);
    }
  }

  /** v1 workspaces have a compound compile block. Keep all previously appended layers. */
  private emitCompile(block: AstBlock, modelName: string) {
    const field = (n: string, d = '') => String(block.fields?.[n] ?? d);
    const inp = (n: string) => pickBlock(block.inputs?.[n]);
    const optName = field('OPTIMIZER', 'adam') === 'sgd' ? 'SGD' : 'Adam';
    const lr = this.expr(inp('LR'));
    const loss = field('LOSS', 'crossentropy');
    this.imports.add('optim');
    this.imports.add('nn');

    this.line(`optimizer = optim.${optName}(${modelName}.parameters(), lr=${lr})`);
    this.line(loss === 'mse' ? 'loss_fn = nn.MSELoss()' : 'loss_fn = nn.CrossEntropyLoss()');
  }

  private emitTrain(block: AstBlock) {
    const inp = (n: string) => pickBlock(block.inputs?.[n]);
    const epochs = this.expr(inp('EPOCHS'));
    const batch = this.expr(inp('BATCH'));
    const x = this.expr(inp('X'));
    const y = this.expr(inp('Y'));
    const modelName = this.blockVar(inp('MODEL')) ?? this.defaultModelName;
    if (block.type === 'eidovel_resume') {
      this.imports.add('helpers');
      const options = this.plans.has(modelName) ? ', **' + modelName + '_options' : '';
      this.line('# Continue from the saved weights, optimizer and epoch history.');
      this.line(`report = resume_training(${modelName}, ${x}, ${y}, additional_epochs=${epochs}, batch_size=${batch}${options})`);
      this.line('losses, accuracies = report["loss"], report["acc"]');
      this.line(modelName + '.eval()');
      return;
    }
    if (this.plans.has(modelName) || this.graphModels.has(modelName)) {
      const options = this.plans.has(modelName) ? ', **' + modelName + '_options' : '';
      this.line(`report = fit(${modelName}, ${x}, ${y}, optimizer, loss_fn, epochs=${epochs}, batch_size=${batch}${options})`);
      this.line('losses, accuracies = report["loss"], report["acc"]');
      this.line(modelName + '.eval()');
      return;
    }
    this.imports.add('data');
    const loss = this.objectives.get(modelName);
    this.line(`${modelName}.train()`);
    this.line(`# train for ${epochs} epochs, batch size ${batch}`);
    this.line(`loader = DataLoader(TensorDataset(${x}, ${y}), batch_size=${batch}, shuffle=True)`);
    this.line('losses, accuracies = [], []');
    this.line('report = {"loss": losses, "acc": accuracies, "lr": []}');
    this.line(`for epoch in range(${epochs}):`);
    this.indent += 1;
    const classification = loss === 'crossentropy' || loss === 'bce';
    this.line('report["lr"].append(optimizer.param_groups[0]["lr"])');
    this.line('total_loss, correct = 0.0, 0');
    this.line('for xb, yb in loader:');
    this.indent += 1;
    this.line('optimizer.zero_grad()');
    const targets = loss && loss !== 'crossentropy' ? 'yb.float().reshape(-1, 1)' : 'yb.long()';
    this.line(`out = ${modelName}(xb)`);
    this.line(`loss = loss_fn(out, ${targets})`);
    this.line('total_loss += loss.item() * len(xb)');
    if (classification) {
      const threshold = this.outputs.get(modelName) === 'eidovel_sigmoid' ? '0.5' : '0';
      const predicted = loss === 'bce' ? `(out.flatten() > ${threshold})` : 'out.argmax(1)';
      this.line(`correct += (${predicted} == yb.flatten()).sum().item()`);
    }
    this.line('loss.backward()');
    this.line('optimizer.step()');
    this.indent -= 1;
    this.line('losses.append(total_loss / len(loader.dataset))');
    if (classification) this.line('accuracies.append(correct / len(loader.dataset))');
    this.indent -= 1;
    this.line('report["best_epoch"] = losses.index(min(losses)) + 1');
    this.line(`${modelName}.eval()`);
  }

  private predict(name: string, inputs: string) {
    if (this.graphModels.has(name)) return `predict_graph(${name}, ${inputs})`;
    if (this.loadedModels.has(name)) return `predict_eidovel_model(${name}, ${inputs})`;
    const output = this.outputs.get(name);
    const scores = `${name}(${inputs})`;
    const loss = this.objectives.get(name);
    if (loss === 'bce') {
      const positive = output === 'eidovel_sigmoid' ? scores : `${scores}.sigmoid()`;
      this.imports.add('torch');
      return `torch.cat((1 - ${positive}, ${positive}), dim=1)`;
    }
    if (loss && loss !== 'crossentropy') return `${scores}.flatten()`;
    return output === 'eidovel_softmax' ? scores : `${scores}.softmax(dim=1)`;
  }

  private blockVar(block: AstBlock | AstShadow | null | undefined): string | null {
    if (!block) return null;
    const b = block as AstBlock;
    if (b.type === 'variables_get') return this.varField(b.fields?.['VAR'], 'x');
    return null;
  }

  private expr(block: AstBlock | AstShadow | null | undefined): string {
    if (!block) return 'None';
    const b = block as AstBlock;
    const field = (n: string, d = '') => String(b.fields?.[n] ?? d);
    const inp = (n: string) => pickBlock(b.inputs?.[n]);
    const expr = (child: AstBlock | null) => this.expr(child);
    if (b.type === 'eidovel_module_width') return '_width';
    if (b.type === 'eidovel_module_setting') {
      return '_settings.get(' + JSON.stringify(field('KEY').trim()) + ', ' + (inp('DEFAULT') ? expr(inp('DEFAULT')) : '1') + ')';
    }
    if (b.type === 'eidovel_module_port') return '_ports[' + (Number(field('INDEX', '1')) - 1) + ']';
    if (b.type === 'eidovel_module_output') return expr(inp('SOURCE')) + '[' + (Number(field('INDEX', '1')) - 1) + ']';
    if (b.type.startsWith('eidovel_module_')) {
      this.imports.add('helpers');
      const source = expr(inp('SOURCE'));
      const options = (inp('WIDTH') ? ', width=' + expr(inp('WIDTH')) : '') +
        (inp('SETTINGS') ? ', settings=' + expr(inp('SETTINGS')) : '') +
        ', shared=' + (field('WEIGHTS') === 'shared' ? 'True' : 'False');
      const name = this.moduleName(b);
      if (b.type === 'eidovel_module_scan') {
        return 'scan_cell(' + name + ', ' + source + ', initial=' + expr(inp('STATE')) +
          ', mask=' + expr(inp('MASK')) + ', return_mode=' + JSON.stringify(field('RETURN', 'last')) +
          ', detach=' + (field('DETACH').toLowerCase() === 'true' ? 'True' : 'False') + options + ')';
      }
      if (b.type === 'eidovel_module_repeat') {
        return 'repeat_module(' + name + ', ' + source + ', times=' + expr(inp('TIMES')) + options + ')';
      }
      return name + '(' + source + options + ')';
    }
    if (b.type === 'eidovel_component_width') return 'width';
    if (b.type === 'eidovel_component') {
      const width = inp('WIDTH');
      return `${this.componentName(b)}(${width ? this.expr(width) : '8'}, shared=${field('WEIGHTS') === 'shared' ? 'True' : 'False'})`;
    }
    const extra = manualPython(b, expr) ?? composerPython(b, expr) ?? workshopPython(b, expr) ?? advancedPython(b, expr) ?? imagePython(b, expr);
    if (extra !== undefined) {
      this.imports.add('helpers');
      this.imports.add('torch');
      if (extra.includes('nn.')) this.imports.add('nn');
      return extra;
    }
    const tensor = tensorPython(b, child => this.expr(child));
    if (tensor !== undefined) {
      this.imports.add('torch');
      return tensor;
    }
    if (isDataOp(b.type)) {
      const args=Object.keys(b.inputs ?? {}).map(key=>key.toLowerCase()+'='+this.expr(pickBlock(b.inputs?.[key])));
      return b.type.slice(8)+'('+[...args,...Object.entries(b.fields ?? {}).map(([k,v])=>k.toLowerCase()+'='+JSON.stringify(v))].join(', ')+')';
    }
    const table = tablePython(b, child => this.expr(child));
    if (table !== undefined) {
      if (b.type === 'eidovel_parse_data' || b.type === 'eidovel_format_data') {
        const format = field('FORMAT', 'csv');
        if (format === 'csv' && b.type === 'eidovel_parse_data') this.imports.add('io');
        if (format === 'csv') this.imports.add('pd');
        if (format === 'json') this.imports.add('json');
      } else {
        this.imports.add('pd');
      }
      return table;
    }
    const network = networkExpression(b, child => this.expr(child));
    if (network !== undefined) {
      this.imports.add('nn');
      if (network.includes('optim.')) this.imports.add('optim');
      return network;
    }
    const arg = (n: string) => this.expr(inp(n));
    switch (b.type) {
      case 'eidovel_choose_file': return 'input("Filename: ")';
      case 'eidovel_call': return this.call(b);
      case 'logic_null': return 'None';
      case 'eidovel_type':
        this.imports.add('eidovel_type');
        return `eidovel_type(${arg('VALUE')})`;
      case 'eidovel_convert': {
        const functions: Record<string, string> = { number: 'float', integer: 'int', text: 'str', boolean: 'bool', list: 'list' };
        if (field('TYPE') === 'boolean') return `(lambda v: bool(v) and v not in ('false', '0'))(${arg('VALUE')})`;
        return `${functions[field('TYPE')] ?? 'float'}(${arg('VALUE')})`;
      }
      case 'eidovel_is_type': {
        if (field('TYPE') === 'table') {
          this.imports.add('pd');
          return `isinstance(${arg('VALUE')}, pd.DataFrame)`;
        }
        const types: Record<string, string> = { text: 'str', boolean: 'bool', list: 'list', dictionary: 'dict', null: 'type(None)', dataset: 'Dataset', model: 'nn.Module', tensor: 'torch.Tensor' };
        if (field('TYPE') === 'number') return `(type(${arg('VALUE')}) in (int, float))`;
        if (field('TYPE') === 'integer') return `(type(${arg('VALUE')}) is int)`;
        if (field('TYPE') === 'model') this.imports.add('nn');
        if (field('TYPE') === 'tensor') this.imports.add('torch');
        return `isinstance(${arg('VALUE')}, ${types[field('TYPE')] ?? 'object'})`;
      }
      case 'eidovel_dict': {
        const entries = Array.from({ length: pairCount(b) }, (_, i) =>
          `str(${arg(`KEY${i}`)}): ${arg(`VALUE${i}`)}`);
        return `{${entries.join(', ')}}`;
      }
      case 'eidovel_dict_get': return `${arg('DICT')}[str(${arg('KEY')})]`;
      case 'eidovel_dict_has': return `(str(${arg('KEY')}) in ${arg('DICT')})`;
      case 'eidovel_dict_values': return `list(${arg('DICT')}.values())`;
      case 'eidovel_dict_keys': return `list(${arg('DICT')}.keys())`;
      case 'eidovel_dict_length': return `len(${arg('DICT')})`;
      case 'eidovel_empty_list': return '[]';
      case 'eidovel_list_contains': return `(${arg('VALUE')} in ${arg('LIST')})`;
      case 'eidovel_list_slice': return `${arg('LIST')}[${arg('START')} - 1:${arg('END')}]`;
      case 'eidovel_split_text':
        if (inp('SEP')?.type === 'text' && !inp('SEP')?.fields?.TEXT) return `list(${arg('TEXT')})`;
        return `${arg('TEXT')}.split(${arg('SEP')})`;
      case 'eidovel_replace_text': return `${arg('TEXT')}.replace(${arg('FIND')}, ${arg('WITH')})`;
      case 'eidovel_text_slice': return `${arg('TEXT')}[${arg('START')} - 1:${arg('END')}]`;
      case 'eidovel_character': return `${arg('TEXT')}[${arg('INDEX')} - 1]`;
      case 'text_length': return `len(${arg('VALUE')})`;
      case 'text_isEmpty': return `(not ${arg('VALUE')})`;
      case 'text_trim': {
        const side = field('MODE') === 'LEFT' ? 'l' : field('MODE') === 'RIGHT' ? 'r' : '';
        return `${arg('TEXT')}.${side}strip()`;
      }
      case 'text_changeCase': {
        const fn = field('CASE') === 'LOWERCASE' ? 'lower' : field('CASE') === 'UPPERCASE' ? 'upper' : 'title';
        return `${arg('TEXT')}.${fn}()`;
      }
      case 'math_number':
        return field('NUM', '0');
      case 'text':
        return JSON.stringify(field('TEXT', ''));
      case 'logic_boolean':
        return field('BOOL') === 'TRUE' ? 'True' : 'False';
      case 'variables_get':
        return this.varField(b.fields?.['VAR'], 'x');
      case 'eidovel_dimension': {
        const op:Record<string,string>={add:'+',subtract:'-',multiply:'*',divide:'/',floor:'//',remainder:'%'};
        const mode=field('MODE','value');
        if(mode==='value')return arg('A');
        if(mode==='round')return 'round('+arg('A')+')';
        if(mode==='min'||mode==='max')return mode+'('+arg('A')+', '+arg('B')+')';
        return '('+arg('A')+' '+op[mode]+' '+arg('B')+')';
      }
      case 'math_arithmetic': {
        const op: Record<string, string> = { ADD: '+', MINUS: '-', MULTIPLY: '*', DIVIDE: '/', POWER: '**' };
        return `(${this.expr(inp('A'))} ${op[field('OP')] ?? '+'} ${this.expr(inp('B'))})`;
      }
      case 'math_modulo':
        return `(${this.expr(inp('DIVIDEND'))} % ${this.expr(inp('DIVISOR'))})`;
      case 'math_random_int':
        this.imports.add('random');
        return `random.randint(${arg('FROM')}, ${arg('TO')})`;
      case 'math_constrain':
        return `min(${arg('HIGH')}, max(${arg('LOW')}, ${arg('VALUE')}))`;
      case 'math_trig':
      case 'math_single':
      case 'math_round': {
        const functions: Record<string, string> = {
          ABS: 'abs', ROOT: 'math.sqrt', ROUND: 'round', ROUNDUP: 'math.ceil', ROUNDDOWN: 'math.floor',
          LN: 'math.log', EXP: 'math.exp', LOG10: 'math.log10', SIN: 'math.sin', COS: 'math.cos',
          TAN: 'math.tan', ASIN: 'math.asin', ACOS: 'math.acos', ATAN: 'math.atan',
        };
        if (field('OP') === 'POW10') return `(10 ** ${arg('NUM')})`;
        if (field('OP') === 'NEG') return `(-${arg('NUM')})`;
        const fn = functions[field('OP')] ?? 'round';
        if (fn.startsWith('math.')) this.imports.add('math');
        return `${fn}(${arg('NUM')})`;
      }
      case 'logic_compare': {
        const op: Record<string, string> = { EQ: '==', NEQ: '!=', LT: '<', LTE: '<=', GT: '>', GTE: '>=' };
        return `(${this.expr(inp('A'))} ${op[field('OP')] ?? '=='} ${this.expr(inp('B'))})`;
      }
      case 'logic_operation':
        return `(${this.expr(inp('A'))} ${field('OP') === 'AND' ? 'and' : 'or'} ${this.expr(inp('B'))})`;
      case 'logic_negate':
        return `(not ${this.expr(inp('BOOL'))})`;
      case 'logic_ternary':
        return `(${this.expr(inp('THEN'))} if ${this.expr(inp('IF'))} else ${this.expr(inp('ELSE'))})`;
      case 'text_join': {
        const count = (b.extraState as { itemCount?: number; itemCount_?: number } | undefined)?.itemCount ?? 2;
        const parts: string[] = [];
        for (let i = 0; i < count; i++) parts.push(`str(${this.expr(inp(`ADD${i}`))})`);
        return parts.length ? `(${parts.join(' + ')})` : "''";
      }
      case 'eidovel_dataset':
        this.imports.add('torch');
        return `load_dataset(${JSON.stringify(field('DATASET', 'Iris'))})`;
      case 'eidovel_shuffle':
        return `${this.expr(inp('DATASET'))}.shuffle()`;
      case 'eidovel_split':
        return `split(${this.expr(inp('DATASET'))}, test=${this.expr(inp('PERCENT'))} / 100)`;
      case 'eidovel_split_part':
        return `${this.expr(inp('SPLIT'))}.${['test','validation'].includes(field('PART')) ? field('PART') : 'train'}`;
      case 'eidovel_features':
        return `${this.expr(inp('DATASET'))}.features()`;
      case 'eidovel_labels': {
        this.imports.add('torch');
        const task = this.datasetTask(inp('DATASET'));
        const cast = task === 'regression' ? '.float()' : task === 'classification' ? '.long()' : '';
        return `${arg('DATASET')}.labels()${cast}`;
      }
      case 'eidovel_classes':
        return `${this.expr(inp('DATASET'))}.class_names`;
      case 'eidovel_normalise':
        return `(lambda x: (x - x.mean(0)) / x.std(0, unbiased=False).clamp_min(1e-8))(${arg('TENSOR')})`;
      case 'eidovel_slice':
        return `${this.expr(inp('TENSOR'))}[${this.expr(inp('FROM'))}:${this.expr(inp('TO'))}]`;
      case 'eidovel_noise':
        this.imports.add('torch');
        return `(lambda x: x + ${arg('AMOUNT')} * (torch.rand_like(x) * 2 - 1))(${arg('TENSOR')})`;
      case 'eidovel_tensor':
        this.imports.add('torch');
        return `torch.tensor(${this.expr(inp('LIST'))}, dtype=torch.float32)`;
      case 'lists_create_with': {
        const count =
          (b.extraState as { itemCount?: number; itemCount_?: number } | undefined)?.itemCount ??
          (b.extraState as { itemCount_?: number } | undefined)?.itemCount_ ??
          2;
        const parts: string[] = [];
        for (let i = 0; i < count; i++) parts.push(this.expr(inp(`ADD${i}`)));
        return `[${parts.join(', ')}]`;
      }
      case 'eidovel_tensor_rows': return `${arg('TENSOR')}.shape[0]`;
      case 'eidovel_tensor_cols':
        this.imports.add('math');
        return `math.prod(${arg('TENSOR')}.shape[1:])`;
      case 'eidovel_last_report': return 'report';
      case 'eidovel_epochs': return `len(${inp('REPORT') ? arg('REPORT') + '["losses"]' : 'losses'})`;
      case 'eidovel_losses': return inp('REPORT') ? arg('REPORT') + '["losses"]' : 'losses';
      case 'eidovel_shape':
        return `tuple(${this.expr(inp('VALUE'))}.shape)`;
      case 'eidovel_new_model':
        this.imports.add('nn');
        return `nn.Sequential()`;
      case 'eidovel_accuracy':
        return `((${this.predict(this.expr(inp('MODEL')), this.expr(inp('X')))}.argmax(1) == ${this.expr(inp('Y'))}).float().mean().item())`;
      case 'eidovel_loss':
        return `loss_fn(${this.expr(inp('MODEL'))}(${this.expr(inp('X'))}), ${this.expr(inp('Y'))}).item()`;
      case 'eidovel_confusion':
        return `confusion_matrix(${this.expr(inp('MODEL'))}, ${this.expr(inp('X'))}, ${this.expr(inp('Y'))})`;
      case 'eidovel_predict':
        return this.predict(this.expr(inp('MODEL')), this.expr(inp('X')));
      case 'eidovel_final_loss':
        return `losses[-1]`;
      case 'eidovel_final_acc':
        return `accuracies[-1]`;
      case 'eidovel_list_item':
        return `${this.expr(inp('LIST'))}[${this.expr(inp('INDEX'))} - 1]`;
      case 'eidovel_list_length':
        return `len(${this.expr(inp('LIST'))})`;
      default:
        return `0  # TODO: ${b.type}`;
    }
  }
}

/** Convert a saved Blockly workspace into a PyTorch preview string. */
export function workspaceToPython(state: WorkspaceState): string {
  return new PyEmitter(state).generate();
}

export type { WorkspaceState };
