import { useState } from "react";
import type { Category } from "../types";

export function ClassPicker({ categories, onPick, onClose }: { categories: Category[]; onPick: (c: Category) => void; onClose: () => void }) {
  const [q, setQ] = useState("");
  const [idx, setIdx] = useState(0);
  const norm = q.trim().toLowerCase().replace(/\s+/g, "_");
  const matches = categories
    .filter(c => !norm || c.name.includes(norm) || c.supercategory.includes(norm))
    .sort((a, b) => Number(!a.name.startsWith(norm)) - Number(!b.name.startsWith(norm)));
  return (
    <div className="modal-backdrop" onMouseDown={onClose}>
      <div className="modal picker" onMouseDown={e => e.stopPropagation()}>
        <input autoFocus placeholder="Type a class…" value={q}
          onChange={e => { setQ(e.target.value); setIdx(0); }}
          onKeyDown={e => {
            if (e.key === "Escape") onClose();
            else if (e.key === "ArrowDown") { e.preventDefault(); setIdx(i => Math.min(i + 1, matches.length - 1)); }
            else if (e.key === "ArrowUp") { e.preventDefault(); setIdx(i => Math.max(i - 1, 0)); }
            else if (e.key === "Enter" && matches[idx]) onPick(matches[idx]);
          }} />
        <ul>
          {matches.map((c, i) => (
            <li key={c.id} className={i === idx ? "active" : ""} onMouseEnter={() => setIdx(i)} onClick={() => onPick(c)}>
              <span className="swatch" style={{ background: c.color }} />{c.name}
              <span className="muted small">{c.supercategory}</span>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
