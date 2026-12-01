import { type KeyboardEvent, useEffect, useMemo, useRef, useState } from 'react';

import type { SpanNode } from '../api/types';
import { formatDuration } from '../lib/format';
import { ancestorsOf, flattenSpans, initiallyCollapsed, timeline } from '../lib/spans';

/** Most rows drawn at once. Thousands of rows freeze the browser. */
export const ROW_LIMIT = 500;

/**
 * Indented span list with a duration bar per row. Arrow keys move and select, left and
 * right collapse and expand, Home and End jump to the ends.
 */
export function SpanTree({
  roots,
  selectedId,
  onSelect,
}: {
  roots: SpanNode[];
  selectedId: string | null;
  onSelect: (id: string) => void;
}) {
  const [collapsed, setCollapsed] = useState<ReadonlySet<string>>(() => initiallyCollapsed(roots));
  const [limit, setLimit] = useState(ROW_LIMIT);
  const rows = useRef(new Map<string, HTMLLIElement>());
  const pendingFocus = useRef<string | null>(null);
  const hidden = selectedId ? ancestorsOf(roots, selectedId).filter((id) => collapsed.has(id)) : [];
  // A selected span must stay visible, so its ancestors are always shown open.
  const effective = new Set([...collapsed].filter((id) => !hidden.includes(id)));
  const items = flattenSpans(roots, effective);
  const bars = useMemo(() => timeline(roots), [roots]);
  // The drawn window always contains the selected row.
  const selectedIndex = items.findIndex((item) => item.span.id === selectedId);
  const start = selectedIndex < limit ? 0 : selectedIndex - Math.floor(limit / 2);
  const shown = items.slice(start, start + limit);
  const later = items.length - start - shown.length;

  useEffect(() => {
    if (!selectedId) return;
    const row = rows.current.get(selectedId);
    row?.scrollIntoView?.({ block: 'nearest' });
    if (pendingFocus.current === selectedId) {
      row?.focus();
      pendingFocus.current = null;
    }
  }, [selectedId]);

  const select = (id: string) => {
    onSelect(id);
    const row = rows.current.get(id);
    if (row) row.focus();
    else pendingFocus.current = id;
  };

  const setOpen = (id: string, open: boolean) => {
    const next = new Set(effective);
    if (open) next.delete(id);
    else next.add(id);
    setCollapsed(next);
    // Closing a parent of the selected span moves the selection up to that parent.
    if (!open && selectedId && ancestorsOf(roots, selectedId).includes(id)) select(id);
  };

  const onKeyDown = (event: KeyboardEvent, index: number) => {
    const item = items[index];
    if (!item) return;
    const { span, parentId } = item;
    const hasChildren = span.children.length > 0;
    const open = !effective.has(span.id);
    let target: string | undefined;
    switch (event.key) {
      case 'ArrowDown':
        target = items[index + 1]?.span.id;
        break;
      case 'ArrowUp':
        target = items[index - 1]?.span.id;
        break;
      case 'Home':
        target = items[0]?.span.id;
        break;
      case 'End':
        target = items.at(-1)?.span.id;
        break;
      case 'ArrowRight':
        if (hasChildren && !open) setOpen(span.id, true);
        else if (hasChildren) target = items[index + 1]?.span.id;
        break;
      case 'ArrowLeft':
        if (hasChildren && open) setOpen(span.id, false);
        else target = parentId ?? undefined;
        break;
      case 'Enter':
      case ' ':
        target = span.id;
        break;
      default:
        return;
    }
    event.preventDefault();
    if (target) select(target);
  };

  const focusable = selectedIndex >= 0 ? selectedId : items[0]?.span.id;

  const tree = (
    <ul className="tree" role="tree" aria-label="Spans">
      {shown.map(({ span, level, position, siblings }, offset) => {
        const index = start + offset;
        const bar = bars.get(span.id) ?? { offset: 0, width: 100 };
        const hasChildren = span.children.length > 0;
        const open = !effective.has(span.id);
        const failed = span.status === 'error';
        return (
          <li
            key={span.id}
            ref={(element) => {
              if (element) rows.current.set(span.id, element);
              else rows.current.delete(span.id);
            }}
            role="treeitem"
            aria-level={level}
            aria-posinset={position}
            aria-setsize={siblings}
            aria-selected={span.id === selectedId}
            aria-expanded={hasChildren ? open : undefined}
            aria-label={`${span.name}, ${span.kind}, ${formatDuration(span.duration_ms)}${
              failed ? ', error' : ''
            }`}
            tabIndex={span.id === focusable ? 0 : -1}
            className={failed ? 'tree-row tree-row-error' : 'tree-row'}
            data-span-id={span.id}
            onClick={() => select(span.id)}
            onKeyDown={(event) => onKeyDown(event, index)}
          >
            <span className="tree-label" style={{ paddingLeft: `${(level - 1) * 0.9}rem` }}>
              <span
                className="twisty"
                aria-hidden="true"
                onClick={(event) => {
                  if (!hasChildren) return;
                  event.stopPropagation();
                  setOpen(span.id, !open);
                }}
              >
                {hasChildren ? (open ? '▾' : '▸') : ''}
              </span>
              <span className="kind">{span.kind}</span>
              <span className="tree-name">{span.name}</span>
              {failed && <span className="badge badge-bad">error</span>}
            </span>
            <span className="track" aria-hidden="true">
              <span className="bar" style={{ left: `${bar.offset}%`, width: `${bar.width}%` }} />
            </span>
            <span className="tree-duration">{formatDuration(span.duration_ms)}</span>
          </li>
        );
      })}
    </ul>
  );

  return (
    <div className="tree-wrap">
      {start > 0 && (
        <p className="tree-note">
          {start} earlier spans are not drawn. Press Home to jump to the start.
        </p>
      )}
      {tree}
      {later > 0 && (
        <button type="button" className="tree-more" onClick={() => setLimit(limit + ROW_LIMIT)}>
          Show more spans ({later} hidden)
        </button>
      )}
    </div>
  );
}
