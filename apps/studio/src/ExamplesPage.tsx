import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { ArrowLeft, ArrowUpRight, ChevronDown, Search, X, SlidersHorizontal, ArrowDownWideNarrow } from 'lucide-react';
import Brand from './Brand';
import { buildCatalog, topics, type Topic } from './exampleCatalog';
import ExampleFigure from './ExampleFigure';
import './examples.css';

const onPage = () => window.location.hash === '#examples';

/** Keep Blockly mounted at its real size while the library owns the viewport. */
export function useExamplesPage() {
  const [visible, show] = useState(onPage);
  const studio = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    const sync = () => show(onPage());
    window.addEventListener('hashchange', sync);
    return () => window.removeEventListener('hashchange', sync);
  }, []);
  useLayoutEffect(() => {
    if (!visible) return;
    const node = studio.current!;
    const title = document.title;
    document.title = 'Examples · Gradflow';
    node.inert = true;
    return () => {
      node.inert = false;
      document.title = title;
      trigger.current?.focus({ preventScroll: true });
    };
  }, [visible]);
  const open = () => {
    history.pushState({ fromStudio: true }, '', '#examples');
    show(true);
  };
  const close = useCallback(() => {
    if (history.state?.fromStudio) history.back();
    else {
      history.replaceState(null, '', location.pathname + location.search);
      show(false);
    }
  }, []);
  return { visible, studio, trigger, open, close };
}

const filters = ['All examples', ...(Object.keys(topics) as Topic[])] as const;
type Props = { current: string; dirty: boolean; choose: (id: string) => void; back: () => void };
export default function ExamplesPage({ current, dirty, choose, back }: Props) {
  const [query, search] = useState('');
  const [filter, select] = useState<(typeof filters)[number]>('All examples');
  const [sort, order] = useState('recommended');
  const catalog = useMemo(buildCatalog, []);
  const input = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const page = useRef<HTMLDivElement>(null);
  const visible = useMemo(() => {
    const words = query
      .trim()
      .toLowerCase()
      .split(/[\s/_–-]+/)
      .filter(Boolean);
    const matches = catalog.filter(
      (ex) => (filter === 'All examples' || ex.topic === filter) && words.every((w) => ex.keywords.includes(w)),
    );
    if (sort === 'title') matches.sort((a, b) => a.title.localeCompare(b.title, 'en'));
    if (sort === 'size') matches.sort((a, b) => a.blocks - b.blocks);
    return matches;
  }, [query, filter, sort, catalog]);

  useEffect(() => {
    if (window.matchMedia('(pointer: fine)').matches) input.current?.focus({ preventScroll: true });
    else page.current?.focus({ preventScroll: true });
    const key = (e: KeyboardEvent) => {
      if (e.isComposing || e.defaultPrevented) return;
      if (e.key === 'Escape') {
        e.preventDefault();
        back();
      }
      if (e.key === '/' && !e.metaKey && !e.ctrlKey && !e.altKey && document.activeElement !== input.current) {
        e.preventDefault();
        if (page.current) page.current.scrollTop = 0;
        input.current?.select();
        input.current?.focus();
      }
    };
    document.addEventListener('keydown', key);
    return () => document.removeEventListener('keydown', key);
  }, [back]);
  const reset = () => {
    search('');
    select('All examples');
    input.current?.focus();
  };
  return (
    <div ref={page} className="examples-page" tabIndex={-1}>
      <header className="examples-header">
        <Brand />
        <button className="gallery-back" type="button" onClick={back}>
          <ArrowLeft size={17} />
          Back to Studio
        </button>
      </header>
      <main className="example-library" aria-labelledby="gallery-title">
        <div className="gallery-toolbar">
          <h1 id="gallery-title">
            Examples
          </h1>
          <div className="gallery-search">
            <Search size={18} />
            <input
              ref={input}
              type="search"
              aria-label="Search examples"
              placeholder={`Search ${catalog.length} examples`}
              autoComplete="off"
              spellCheck={false}
              value={query}
              onChange={(e) => search(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'ArrowDown' || e.key === 'Enter') {
                  e.preventDefault();
                  list.current?.querySelector('button')?.focus();
                }
              }}
            />
            {query ? (
              <button
                type="button"
                aria-label="Clear search"
                onClick={() => {
                  search('');
                  input.current?.focus();
                }}
              >
                <X size={16} />
              </button>
            ) : (
              <kbd>/</kbd>
            )}
          </div>
        </div>
        <div className="gallery-tools">
          <div className="gallery-tabs" role="group" aria-label="Filter by topic">
            {filters.map((topic) => (
              <button type="button" key={topic} aria-pressed={filter === topic} onClick={() => select(topic)}>
                {topic}
              </button>
            ))}
          </div>
          <label className="gallery-sort gallery-topics">
            <SlidersHorizontal size={16}/>
            <select aria-label="Filter by topic" value={filter}
              onChange={e => select(e.target.value as typeof filter)}>
              {filters.map(topic => <option key={topic}>{topic}</option>)}
            </select>
            <ChevronDown size={16}/>
          </label>
          <div className="gallery-options">
          <span className="gallery-count" aria-live="polite">{visible.length} {visible.length === 1 ? 'example' : 'examples'}</span>
          <label className="gallery-sort">
            <ArrowDownWideNarrow size={16} />
            <select aria-label="Sort examples" value={sort} onChange={(e) => order(e.target.value)}>
              <option value="recommended">Recommended</option>
              <option value="title">Name A–Z</option>
              <option value="size">Fewest blocks</option>
            </select>
            <ChevronDown size={16} />
          </label>
          </div>
        </div>
        {dirty && (
          <p role="status">Apply or discard your network edits in Studio before opening another example.</p>
        )}
        {!visible.length ? (
          <div className="gallery-empty">
            <Search size={32} />
            <h2>No matching examples</h2>
            <p>Try a different search or choose another topic.</p>
            <button type="button" className="gallery-back" onClick={reset}>
              Clear filters
            </button>
          </div>
        ) : (
          <div
            className="example-grid"
            ref={list}
            onKeyDown={(e) => {
              if (!e.key.startsWith('Arrow') || e.altKey || e.ctrlKey || e.metaKey) return;
              const grid = e.currentTarget;
              const cols = getComputedStyle(grid).gridTemplateColumns.split(' ').length;
              const step: Record<string, number> = {
                ArrowDown: cols,
                ArrowUp: -cols,
                ArrowRight: 1,
                ArrowLeft: -1,
              };
              const i = Array.from(grid.children).indexOf(e.target as Element);
              if (i < 0) return;
              e.preventDefault();
              const next = i + step[e.key];
              if (next < 0) input.current?.focus();
              else (grid.children[next] as HTMLButtonElement | undefined)?.focus();
            }}
          >
            {visible.map(({ id, title, topic, blocks, summary }) => (
              <button
                key={id}
                type="button"
                data-example-id={id}
                disabled={dirty}
                className="example-card"
                aria-current={current === id ? 'true' : undefined}
                onClick={() => choose(id)}
              >
                <span className="example-preview">
                  <ExampleFigure id={id} />
                </span>
                <span className="example-info">
                  <span className="example-title">
                    {title}
                    <ArrowUpRight size={18} />
                  </span>
                  <span className="example-summary">{summary}</span>
                  <span className="example-meta">
                    <span>{topic}</span>
                    {current === id && <span className="example-current">In studio</span>}
                    <span className="example-count">
                      {blocks} {blocks === 1 ? 'block' : 'blocks'}
                    </span>
                  </span>
                </span>
              </button>
            ))}
          </div>
        )}
      </main>
    </div>
  );
}
