import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, ApiError, errorMessage } from "../api";
import { AnnotationCanvas, type CanvasHandle } from "../components/AnnotationCanvas";
import { ClassPicker } from "../components/ClassPicker";
import { HelpOverlay } from "../components/HelpOverlay";
import { textOn } from "../components/color";
import { useToasts } from "../components/Toasts";
import { isVisible, needsReview, useEditor } from "../editorStore";
import type { Category, ImageTask, Issue, Project } from "../types";

type Mode = "review" | "qa";
interface Props { project: Project; mode: Mode; initialImageId?: string | null; onExit: () => void }
interface Done { id: string; file_name: string; thumb_url: string | null; status: string; seconds: number | null }

const AUTOSAVE_MS = 500;
const HEARTBEAT_MS = 120_000;
const FLAG_REASONS = ["ambiguous", "poor_quality", "privacy", "wrong_project", "other"] as const;

function preload(url: string) { const i = new window.Image(); i.src = url; }

export function Annotate({ project, mode, initialImageId, onExit }: Props) {
  const categories = useMemo(() => new Map<number, Category>(project.categories.map(c => [c.id, c])), [project]);
  const byHotkey = useMemo(() => new Map(project.categories.filter(c => c.hotkey).map(c => [c.hotkey!, c])), [project]);
  const toast = useToasts();
  const ed = useEditor();
  const canvas = useRef<CanvasHandle>(null);

  const [loading, setLoading] = useState(true);
  const [empty, setEmpty] = useState(false);
  const [issues, setIssues] = useState<Issue[]>([]);
  const [saveState, setSaveState] = useState<"saved" | "saving" | "dirty" | "error">("saved");
  const [done, setDone] = useState<Done[]>([]);
  const [dialog, setDialog] = useState<null | "help" | "flag" | "reject" | "class">(null);
  const [busy, setBusy] = useState(false);

  const prefetched = useRef<ImageTask | null>(null);
  const skipped = useRef<string[]>([]);
  const savedRevision = useRef(0);
  const inflight = useRef<Promise<void> | null>(null);
  const timer = useRef<number | undefined>();
  const imageRef = useRef<ImageTask | null>(null);
  imageRef.current = ed.image;

  // ------------------------------------------------------------------ loading
  const nextUrl = (exclude: string[]) => {
    const qs = exclude.map(e => `exclude=${encodeURIComponent(e)}`).join("&");
    return `/projects/${project.id}/${mode === "qa" ? "qa" : "tasks"}/next${qs ? `?${qs}` : ""}`;
  };

  const show = useCallback((img: ImageTask) => {
    savedRevision.current = 0;
    useEditor.getState().load(img, project.categories);
    setIssues(img.issues);
    setSaveState("saved");
    setEmpty(false);
  }, [project.categories]);

  const prefetch = useCallback(async (currentId: string) => {
    if (prefetched.current) return;
    try {
      const r = await api<{ image: ImageTask | null }>(nextUrl([currentId, ...skipped.current]));
      if (r.image && imageRef.current?.id !== r.image.id) {
        prefetched.current = r.image;
        preload(r.image.url);
      }
    } catch { /* prefetch is best-effort */ }
  }, [project.id, mode]); // eslint-disable-line react-hooks/exhaustive-deps

  const advance = useCallback(async () => {
    setLoading(true);
    try {
      let img = prefetched.current;
      prefetched.current = null;
      if (!img) img = (await api<{ image: ImageTask | null }>(nextUrl(skipped.current))).image;
      if (!img) { setEmpty(true); useEditor.setState({ image: null, anns: [] }); return; }
      show(img);
      void prefetch(img.id);
    } catch (e) {
      toast.error(errorMessage(e));
    } finally {
      setLoading(false);
    }
  }, [show, prefetch]); // eslint-disable-line react-hooks/exhaustive-deps

  const openImage = useCallback(async (id: string) => {
    await flush();
    setLoading(true);
    try {
      const img = await api<ImageTask>(`/images/${id}/open`, { method: "POST" });
      show(img);
      void prefetch(img.id);
    } catch (e) {
      toast.error(errorMessage(e));
    } finally {
      setLoading(false);
    }
  }, [show, prefetch]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (initialImageId) void openImage(initialImageId); else void advance();
    const release = () => {
      for (const img of [imageRef.current, prefetched.current]) {
        if (img) void api(`/images/${img.id}/release`, { method: "POST", keepalive: true }).catch(() => {});
      }
    };
    window.addEventListener("beforeunload", release);
    return () => { window.removeEventListener("beforeunload", release); release(); useEditor.setState({ image: null, anns: [] }); };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // Keep leases alive while the page is open.
  useEffect(() => {
    const t = window.setInterval(() => {
      for (const img of [imageRef.current, prefetched.current]) {
        if (img) void api(`/images/${img.id}/lease`, { method: "POST" }).catch(() => {});
      }
    }, HEARTBEAT_MS);
    return () => window.clearInterval(t);
  }, []);

  // ------------------------------------------------------------------ autosave
  const save = useCallback(async (): Promise<void> => {
    if (inflight.current) { await inflight.current; return save(); }
    const st = useEditor.getState();
    if (!st.image || st.revision <= savedRevision.current) return;
    const rev = st.revision;
    const body = {
      version: st.image.version,
      annotations: st.anns.map(a => ({ id: a.id, category_id: a.category_id, bbox: a.bbox, status: a.status, attributes: a.attributes })),
    };
    setSaveState("saving");
    const imgId = st.image.id;
    inflight.current = (async () => {
      try {
        const res = await api<ImageTask>(`/images/${imgId}/annotations`, { method: "PUT", body });
        if (useEditor.getState().image?.id !== imgId) return;
        useEditor.getState().setVersion(res.version);
        savedRevision.current = rev;
        setIssues(res.issues);
        setSaveState(useEditor.getState().revision > rev ? "dirty" : "saved");
      } catch (e) {
        setSaveState("error");
        if (e instanceof ApiError && e.status === 409) {
          toast.error("This image changed elsewhere or your lease expired — reloading.");
          try { show(await api<ImageTask>(`/images/${imgId}/open`, { method: "POST" })); } catch { void advance(); }
        } else {
          toast.error(`Save failed: ${errorMessage(e)}`);
        }
        throw e;
      } finally {
        inflight.current = null;
      }
    })();
    await inflight.current;
  }, [show, advance]); // eslint-disable-line react-hooks/exhaustive-deps

  async function flush() {
    window.clearTimeout(timer.current);
    if (inflight.current) await inflight.current.catch(() => {});
    if (useEditor.getState().revision > savedRevision.current) await save();
  }

  useEffect(() => {
    if (!ed.image || ed.revision <= savedRevision.current) return;
    setSaveState("dirty");
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => { void save().catch(() => {}); }, AUTOSAVE_MS);
  }, [ed.revision]); // eslint-disable-line react-hooks/exhaustive-deps

  // ------------------------------------------------------------------ actions
  const record = (img: ImageTask, status: string, seconds: number | null) =>
    setDone(d => [{ id: img.id, file_name: img.file_name, thumb_url: img.thumb_url, status, seconds }, ...d.filter(x => x.id !== img.id)].slice(0, 100));

  const focusIssue = (list: Issue[]) => {
    const first = list.find(i => i.level === "error" && i.annotation_id);
    if (first?.annotation_id) useEditor.getState().select(first.annotation_id);
  };

  async function acceptAllAndNext() {
    const img = useEditor.getState().image;
    if (!img || busy) return;
    setBusy(true);
    try {
      if (mode === "qa") {
        await flush();
        await api(`/images/${img.id}/qa`, { body: { approve: true } });
        record(img, "QA_APPROVED", null);
      } else {
        useEditor.getState().acceptAll();
        await flush();
        const v = useEditor.getState().image?.version;
        const r = await api<{ status: string; warnings: Issue[]; review_seconds: number | null; image_status?: string }>(
          `/images/${img.id}/submit`, { body: { accept_all: true, version: v } });
        const warns = r.warnings.filter(w => w.level === "warning");
        if (warns.length) toast.info(`Submitted with ${warns.length} warning(s): ${warns[0].message}`);
        record(img, r.status, r.review_seconds);
        if (r.image_status === "REVIEWED" && img.task) toast.info("Everyone has finished this image and agreed: it's done.");
        if (r.image_status === "ADJUDICATION") toast.info("Everyone has finished this image; a reviewer will settle the boxes you disagreed on.");
      }
      await advance();
    } catch (e) {
      if (e instanceof ApiError && e.status === 422) {
        const list = (e.detail as { issues: Issue[] }).issues;
        setIssues(list);
        focusIssue(list);
      }
      toast.error(errorMessage(e));
    } finally {
      setBusy(false);
    }
  }

  async function skip() {
    const img = useEditor.getState().image;
    if (!img) return;
    await flush();
    skipped.current.push(img.id);
    await api(`/images/${img.id}/release`, { method: "POST" }).catch(() => {});
    await advance();
  }

  async function flag(reason: string, note: string) {
    const img = useEditor.getState().image;
    if (!img) return;
    setDialog(null);
    try {
      await flush();
      await api(`/images/${img.id}/flag`, { body: { reason, note } });
      record(img, "FLAGGED", null);
      toast.info("Image flagged for a manager.");
      await advance();
    } catch (e) { toast.error(errorMessage(e)); }
  }

  async function reject(comment: string) {
    const img = useEditor.getState().image;
    if (!img) return;
    setDialog(null);
    try {
      await flush();
      await api(`/images/${img.id}/qa`, { body: { approve: false, comment } });
      record(img, "QA_REJECTED", null);
      await advance();
    } catch (e) { toast.error(errorMessage(e)); }
  }

  const cycle = (dir: 1 | -1) => {
    const { anns, showLow, selectedId, select } = useEditor.getState();
    const vis = anns.filter(a => isVisible(a, showLow));
    const ordered = [...vis.filter(needsReview), ...vis.filter(a => !needsReview(a))];
    if (!ordered.length) return;
    const i = ordered.findIndex(a => a.id === selectedId);
    const n = i < 0 ? (dir === 1 ? 0 : ordered.length - 1) : (i + dir + ordered.length) % ordered.length;
    select(ordered[n].id);
  };

  // ------------------------------------------------------------------ keyboard
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (dialog || t.closest("input, textarea, select, [contenteditable=true]")) return;
      const s = useEditor.getState();
      const sel = s.anns.find(a => a.id === s.selectedId);
      const mod = e.metaKey || e.ctrlKey;
      const key = e.key;

      if (mod && key.toLowerCase() === "z") { e.preventDefault(); e.shiftKey ? s.redo() : s.undo(); return; }
      if (mod && key.toLowerCase() === "y") { e.preventDefault(); s.redo(); return; }
      if (mod) return;

      if (key === " " || key === "Enter") { e.preventDefault(); if (!e.repeat) void acceptAllAndNext(); return; }
      if (key === "Tab") { e.preventDefault(); cycle(e.shiftKey ? -1 : 1); return; }
      if (key === "`") { s.setHideAll(true); return; }
      if (key === "Escape") { s.drawMode ? s.setDrawMode(false) : s.select(null); return; }

      if (key.startsWith("Arrow") && sel) {
        e.preventDefault();
        const d = e.shiftKey ? 10 : 1;
        const [x, y, w, h] = sel.bbox;
        const dx = key === "ArrowLeft" ? -d : key === "ArrowRight" ? d : 0;
        const dy = key === "ArrowUp" ? -d : key === "ArrowDown" ? d : 0;
        const next: [number, number, number, number] = e.altKey
          ? [x, y, Math.max(1, w + dx), Math.max(1, h + dy)]  // Alt: resize right/bottom edge
          : [Math.max(0, Math.min(x + dx, s.image!.width - w)), Math.max(0, Math.min(y + dy, s.image!.height - h)), w, h];
        s.updateBox(sel.id, { bbox: next }, { coalesce: e.repeat });
        return;
      }

      if (/^[1-9]$/.test(key)) {
        const cat = byHotkey.get(Number(key));
        if (!cat) return;
        if (sel) s.updateBox(sel.id, { category_id: cat.id }); else s.setDrawCategory(cat.id);
        return;
      }

      switch (key.toLowerCase()) {
        case "a": if (sel) s.acceptBox(sel.id); break;
        case "b": s.setDrawMode(!s.drawMode); break;
        case "d": case "backspace": case "delete": if (sel) { e.preventDefault(); s.deleteBox(sel.id); } break;
        case "c": setDialog("class"); break;
        case "h": s.toggleLow(); break;
        case "z": canvas.current?.zoomToSelected(); break;
        case "0": canvas.current?.fit(); break;
        case "f":
          if (mode !== "review") break;
          if (s.image?.task) toast.info("Images labeled by several annotators can't be flagged; skip it (S) instead.");
          else setDialog("flag");
          break;
        case "r": if (mode === "qa" && s.image?.status !== "ADJUDICATION") setDialog("reject"); break;
        case "s": void skip(); break;
        case "?": setDialog("help"); break;
      }
    };
    const up = (e: KeyboardEvent) => { if (e.key === "`") useEditor.getState().setHideAll(false); };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => { window.removeEventListener("keydown", down); window.removeEventListener("keyup", up); };
  }); // re-bind each render so handlers see fresh state

  // ------------------------------------------------------------------ render
  const img = ed.image;
  const visible = ed.anns.filter(a => isVisible(a, ed.showLow));
  const hiddenLow = ed.anns.filter(a => a.band === "low" && a.status === "proposed").length;
  const pendingCount = visible.filter(needsReview).length;
  const selected = ed.anns.find(a => a.id === ed.selectedId) ?? null;
  const secs = done.map(d => d.seconds).filter((s): s is number => s != null);
  const avg = secs.length ? secs.reduce((a, b) => a + b, 0) / secs.length : null;
  const attrSpec = project.settings.attributes ?? {};
  const issueFor = new Map(issues.filter(i => i.annotation_id).map(i => [i.annotation_id!, i]));

  return (
    <div className="annotate">
      <header className="topbar">
        <button className="ghost" onClick={async () => { await flush(); onExit(); }}>← {project.name}</button>
        <span className={`mode-pill ${mode}`}>{mode === "qa" ? "QA review" : "Annotate"}</span>
        <div className="grow" />
        <span className="muted">{done.length} done this session{avg != null && ` · ${avg.toFixed(1)} s/img avg`}</span>
        <span className={`save-state ${saveState}`}>{{ saved: "Saved", saving: "Saving…", dirty: "Unsaved", error: "Save failed" }[saveState]}</span>
        <button className="ghost" onClick={() => setDialog("help")} title="Keyboard shortcuts (?)">?</button>
      </header>

      <aside className="panel left">
        <h3>Session</h3>
        {done.length === 0 && <p className="muted small">Images you finish appear here. Click one to reopen it.</p>}
        <ul className="history">
          {done.map(d => (
            <li key={d.id} className={img?.id === d.id ? "current" : ""} onClick={() => void openImage(d.id)}>
              {d.thumb_url && <img src={d.thumb_url} alt="" />}
              <div>
                <div className="ellipsis">{d.file_name}</div>
                <span className={`status s-${d.status}`}>{d.status.replace("_", " ").toLowerCase()}</span>
                {d.seconds != null && <span className="muted small"> · {d.seconds.toFixed(1)}s</span>}
              </div>
            </li>
          ))}
        </ul>
      </aside>

      <main className="stage-area">
        {img?.qa_comment && mode === "review" && <div className="banner warn">QA feedback: {img.qa_comment}</div>}
        {img?.task && (
          <div className="banner consensus">
            <b>Independent labeling</b> — you're one of {img.consensus?.annotators ?? "several"} annotators on this image. Nobody sees anyone else's boxes; the results are merged automatically when all of you are done.
            {img.task.status === "submitted" && " You already submitted this one; changes need another submit."}
          </div>
        )}
        {mode === "qa" && img?.status === "ADJUDICATION" && (
          <div className="banner warn">
            <b>Annotators disagreed</b> ({img.consensus?.users?.filter(Boolean).join(", ")}). Solid boxes were agreed by a majority. For each <b>dashed</b> box, confirm it (<kbd>A</kbd>) or delete it (<kbd>D</kbd>); the label shows how many annotators drew it. Then approve.
          </div>
        )}
        {img?.near_duplicate_of && <div className="banner info">Near-duplicate of another image in this project.</div>}
        {empty ? (
          <div className="empty-state">
            <h2>{mode === "qa" ? "No images waiting for QA" : "Queue is empty"}</h2>
            <p className="muted">{mode === "qa" ? "Ask a manager to sample reviewed images for QA." : "All pre-labeled images have been reviewed. Nice work."}</p>
            <button onClick={() => void advance()}>Check again</button>
          </div>
        ) : (
          <AnnotationCanvas ref={canvas} categories={categories} />
        )}
        {loading && <div className="loading-veil">Loading…</div>}
      </main>

      <aside className="panel right">
        {img && (
          <>
            <section>
              <h3>Objects <span className="muted">({visible.length})</span></h3>
              <div className="row small muted">
                <span>{pendingCount} to confirm</span>
                {hiddenLow > 0 && <button className="link" onClick={() => ed.toggleLow()}>{ed.showLow ? "Hide" : "Show"} {hiddenLow} suggestion{hiddenLow === 1 ? "" : "s"} (H)</button>}
              </div>
              <ul className="objects">
                {visible.map(a => {
                  const c = categories.get(a.category_id);
                  const iss = issueFor.get(a.id);
                  return (
                    <li key={a.id} className={`${a.id === ed.selectedId ? "sel" : ""} ${needsReview(a) ? "pending" : ""}`} onClick={() => ed.select(a.id)}>
                      <span className={`dot ${a.status === "accepted" ? "solid" : a.band === "low" ? "ghost" : "hollow"}`} style={{ borderColor: c?.color, background: a.status === "accepted" ? c?.color : undefined }} />
                      <span className="grow">{c?.name}{(a.edited || a.source === "model_edited") && " ✎"}</span>
                      {iss && <span className={`issue-dot ${iss.level}`} title={iss.message}>!</span>}
                      <span className="muted mono" title={a.consensus ? Object.entries(a.consensus.classes).map(([k, v]) => `${k}: ${v}`).join(", ") : undefined}>
                        {a.consensus ? `${a.consensus.votes}/${a.consensus.of} votes` : a.confidence != null ? a.confidence.toFixed(2) : "human"}
                      </span>
                    </li>
                  );
                })}
              </ul>
            </section>

            <section>
              <h3>{selected ? "Selected box" : "Draw class"}</h3>
              <div className="cat-grid">
                {project.categories.map(c => {
                  const active = selected ? selected.category_id === c.id : ed.drawCategoryId === c.id;
                  return (
                    <button key={c.id} className={`cat ${active ? "active" : ""}`}
                      style={active ? { background: c.color, color: textOn(c.color), borderColor: c.color } : { borderColor: c.color }}
                      onClick={() => selected ? ed.updateBox(selected.id, { category_id: c.id }) : ed.setDrawCategory(c.id)}>
                      {c.hotkey && <kbd>{c.hotkey}</kbd>}{c.name}
                    </button>
                  );
                })}
              </div>
              {selected && (selected.alternatives?.length ?? 0) > 0 && (
                <div className="alts small">
                  <span className="muted">Model also suggested</span>
                  {selected.alternatives!.filter(a => a.category_id !== selected.category_id).map(a => (
                    <button key={a.category_id} className="link" onClick={() => ed.updateBox(selected.id, { category_id: a.category_id })}>
                      {a.category} {a.confidence.toFixed(2)}
                    </button>
                  ))}
                </div>
              )}
              {selected && (
                <div className="attrs">
                  {Object.entries(attrSpec).map(([name, spec]) =>
                    spec === "bool" ? (
                      <label key={name} className="check">
                        <input type="checkbox" checked={!!selected.attributes[name]}
                          onChange={e => ed.updateBox(selected.id, { attributes: { ...selected.attributes, [name]: e.target.checked } })} />
                        {name}
                      </label>
                    ) : (
                      <label key={name} className="select">
                        {name}
                        <select value={String(selected.attributes[name] ?? spec[0])}
                          onChange={e => ed.updateBox(selected.id, { attributes: { ...selected.attributes, [name]: e.target.value } })}>
                          {spec.map(v => <option key={v}>{v}</option>)}
                        </select>
                      </label>
                    ))}
                  <div className="row">
                    {selected.status === "proposed" && <button onClick={() => ed.acceptBox(selected.id)}>Confirm (A)</button>}
                    <button className="danger" onClick={() => ed.deleteBox(selected.id)}>Delete (D)</button>
                  </div>
                  <p className="muted small mono">
                    {selected.bbox.map(v => Math.round(v)).join(", ")} · {selected.source}{selected.confidence != null && ` · conf ${selected.confidence.toFixed(3)}`}
                  </p>
                </div>
              )}
            </section>

            {issues.length > 0 && (
              <section>
                <h3>Checks</h3>
                <ul className="issues">
                  {issues.map((i, n) => (
                    <li key={n} className={i.level} onClick={() => i.annotation_id && ed.select(i.annotation_id)}>
                      <span className="grow">{i.message ?? i.code}</span>
                      {i.annotation_id && (i.code === "duplicate" || i.code === "too_small" || i.code === "zero_area") && (
                        <button className="link" title="Delete this box" onClick={e => { e.stopPropagation(); ed.deleteBox(i.annotation_id!); }}>Remove</button>
                      )}
                    </li>
                  ))}
                </ul>
              </section>
            )}

            <section className="meta small muted">
              <div className="ellipsis" title={img.file_name}>{img.file_name}</div>
              <div>{img.width}×{img.height} · uncertainty {img.uncertainty.toFixed(2)}</div>
              {img.model_version && <div className="ellipsis">model {img.model_version}</div>}
              {img.assigned_to && <div>assigned to {img.assigned_to}</div>}
              {img.reviewed_by && <div>reviewed by {img.reviewed_by}</div>}
              {img.consensus?.agreement != null && <div>annotator agreement {(img.consensus.agreement * 100).toFixed(0)}%</div>}
            </section>
          </>
        )}
      </aside>

      <footer className="actionbar">
        {mode === "review" ? (
          <>
            <button className="primary" disabled={!img || busy} onClick={() => void acceptAllAndNext()}>
              Accept all &amp; next <kbd>Space</kbd>
            </button>
            <button disabled={!img} onClick={() => ed.setDrawMode(!ed.drawMode)} className={ed.drawMode ? "active" : ""}>New box <kbd>B</kbd></button>
            <button disabled={!img} onClick={() => void skip()}>Skip <kbd>S</kbd></button>
            {!img?.task && <button disabled={!img} onClick={() => setDialog("flag")}>Flag <kbd>F</kbd></button>}
          </>
        ) : (
          <>
            <button className="primary" disabled={!img || busy} onClick={() => void acceptAllAndNext()}>Approve &amp; next <kbd>Space</kbd></button>
            {img?.status !== "ADJUDICATION" && <button className="danger" disabled={!img} onClick={() => setDialog("reject")}>Reject <kbd>R</kbd></button>}
            <button disabled={!img} onClick={() => ed.setDrawMode(!ed.drawMode)} className={ed.drawMode ? "active" : ""}>New box <kbd>B</kbd></button>
            <button disabled={!img} onClick={() => void skip()}>Skip <kbd>S</kbd></button>
          </>
        )}
        <div className="grow" />
        <span className="hints muted small">
          <kbd>Tab</kbd> next box · <kbd>1-9</kbd> class · <kbd>D</kbd> delete · <kbd>H</kbd> suggestions · hold <kbd>`</kbd> hide · <kbd>Z</kbd>/<kbd>0</kbd> zoom · <kbd>⌘Z</kbd> undo
        </span>
      </footer>

      {dialog === "help" && <HelpOverlay mode={mode} onClose={() => setDialog(null)} />}
      {dialog === "class" && (
        <ClassPicker categories={project.categories} onClose={() => setDialog(null)} onPick={c => {
          setDialog(null);
          selected ? ed.updateBox(selected.id, { category_id: c.id }) : ed.setDrawCategory(c.id);
        }} />
      )}
      {dialog === "flag" && <TextDialog title="Flag image" choices={FLAG_REASONS} placeholder="Optional note" submit="Flag" onCancel={() => setDialog(null)} onSubmit={(r, n) => void flag(r!, n)} />}
      {dialog === "reject" && <TextDialog title="Reject — what needs fixing?" placeholder="e.g. missed the dog behind the car" submit="Reject" required onCancel={() => setDialog(null)} onSubmit={(_, n) => void reject(n)} />}
    </div>
  );
}

function TextDialog({ title, choices, placeholder, submit, required, onCancel, onSubmit }: {
  title: string; choices?: readonly string[]; placeholder: string; submit: string; required?: boolean;
  onCancel: () => void; onSubmit: (choice: string | null, text: string) => void;
}) {
  const [choice, setChoice] = useState(choices?.[0] ?? null);
  const [text, setText] = useState("");
  return (
    <div className="modal-backdrop" onMouseDown={onCancel}>
      <form className="modal" onMouseDown={e => e.stopPropagation()} onKeyDown={e => e.key === "Escape" && onCancel()}
        onSubmit={e => { e.preventDefault(); if (!required || text.trim()) onSubmit(choice, text.trim()); }}>
        <h3>{title}</h3>
        {choices && (
          <div className="chips">
            {choices.map(c => <button type="button" key={c} className={c === choice ? "active" : ""} onClick={() => setChoice(c)}>{c.replace("_", " ")}</button>)}
          </div>
        )}
        <textarea autoFocus value={text} onChange={e => setText(e.target.value)} placeholder={placeholder} rows={3}
          onKeyDown={e => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) (e.currentTarget.form as HTMLFormElement).requestSubmit(); }} />
        <div className="row end">
          <button type="button" className="ghost" onClick={onCancel}>Cancel</button>
          <button type="submit" className="primary" disabled={required && !text.trim()}>{submit}</button>
        </div>
      </form>
    </div>
  );
}
