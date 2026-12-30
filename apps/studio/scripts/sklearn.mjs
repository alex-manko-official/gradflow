// Cache the pinned Pyodide distribution next to Studio. User datasets never go to the CDN.
import { createHash } from 'node:crypto';
import { createRequire } from 'node:module';
import { copyFile, mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const source = dirname(require.resolve('pyodide/package.json'));
const { version } = require('pyodide/package.json');
const { packages } = JSON.parse(await readFile(join(source, 'pyodide-lock.json'), 'utf8'));
const dest = fileURLToPath(new URL('../public/sklearn/', import.meta.url));
await mkdir(dest, {recursive:true});
for (const name of ['pyodide.mjs', 'pyodide.asm.mjs', 'pyodide.asm.wasm', 'python_stdlib.zip','pyodide-lock.json']) {
  await copyFile(join(source, name), join(dest, name));
}
const needed = new Set(['pandas', 'scikit-learn']);
for (const name of needed) for (const dep of packages[name].depends) needed.add(dep);
const hash = data => createHash('sha256').update(data).digest('hex');
async function wheel(name) {
  const {file_name, sha256} = packages[name];
  const file = join(dest,file_name);
  const local = await readFile(file).catch(()=>null);
  if (local && hash(local) === sha256) return;
  console.log('Preparing '+file_name);
  const res = await fetch('https://cdn.jsdelivr.net/pyodide/v'+version+'/full/'+file_name, {signal:AbortSignal.timeout(120000)});
  if (!res.ok) throw new Error('HTTP '+res.status+' loading '+file_name);
  const bytes = Buffer.from(await res.arrayBuffer());
  if (hash(bytes) !== sha256) throw new Error('Invalid checksum for '+file_name);
  await writeFile(file, bytes);
}
await Promise.all([...needed].map(wheel));
