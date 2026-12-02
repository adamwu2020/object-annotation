import { useCallback, useEffect, useRef, useState } from "react";
import { api, download, errorMessage } from "../api";
import { useToasts } from "../components/Toasts";
import type { Assignments, DatasetVersion, ImageRow, Job, Project, User } from "../types";

type Tab = "overview" | "images" | "team" | "export" | "settings";
const STATUSES = ["PREPROCESSED", "PRELABELING", "PRELABELED", "IN_REVIEW", "CONSENSUS", "ADJUDICATION", "REVIEWED", "AUTO_ACCEPTED", "QA_APPROVED", "QA_REJECTED", "FLAGGED", "SKIPPED"];
const STATUS_LABEL: Record<string, string> = { CONSENSUS: "independent labeling", ADJUDICATION: "needs decision" };
const statusLabel = (s: string) => STATUS_LABEL[s] ?? s.replace("_", " ").toLowerCase();

/** Pick 2–5 people for independent (consensus) labeling. */
function PeoplePicker({ users, value, onChange }: { users: { username: string; role: string }[]; value: string[]; onChange: (v: string[]) => void }) {
  return (
    <div className="people-picker">
      {users.map(u => (
        <label key={u.username} className={`chip-check${value.includes(u.username) ? " on" : ""}`}>
          <input type="checkbox" checked={value.includes(u.username)}
            onChange={e => onChange(e.target.checked ? [...value, u.username] : value.filter(x => x !== u.username))} />
          {u.username}<span className="muted small"> {u.role}</span>
        </label>
      ))}
    </div>
  );
}
const isManager = (u: User) => u.role === "admin" || u.role === "manager";
const isReviewer = (u: User) => isManager(u) || u.role === "reviewer";

interface Props {
  project: Project; user: User; reload: () => Promise<void>;
  onAnnotate: (imageId?: string) => void; onQA: () => void; onBack: () => void;
}

export function ProjectDetail({ project, user, reload, onAnnotate, onQA, onBack }: Props) {
  const [tab, setTab] = useState<Tab>("overview");
  const tabs: Tab[] = isManager(user) ? ["overview", "images", "team", "export", "settings"] : ["overview", "images"];
  return (
    <div className="page">
      <button className="ghost back" onClick={onBack}>← Projects</button>
      <div className="row">
        <h1 className="grow">{project.name}</h1>
        {isReviewer(user) && <button onClick={onQA}>QA review</button>}
        <button className="primary" onClick={() => onAnnotate()}>Start annotating</button>
      </div>
      <nav className="tabs">
        {tabs.map(t => <button key={t} className={t === tab ? "active" : ""} onClick={() => setTab(t)}>{t}</button>)}
      </nav>
      {tab === "overview" && <Overview project={project} user={user} reload={reload} />}
      {!isManager(user) && !!project.assigned_to_me && (
        <div className="banner-card">You have <b>{project.assigned_to_me}</b> image{project.assigned_to_me === 1 ? "" : "s"} assigned. <b>Start annotating</b> gives you those first.</div>
      )}
      {tab === "images" && <Images project={project} user={user} onOpen={onAnnotate} />}
      {tab === "team" && <Team project={project} user={user} reload={reload} />}
      {tab === "export" && <Export project={project} />}
      {tab === "settings" && <Settings project={project} reload={reload} />}
    </div>
  );
}

// ---------------------------------------------------------------- overview
function Overview({ project, user, reload }: { project: Project; user: User; reload: () => Promise<void> }) {
  const toast = useToasts();
  const [jobs, setJobs] = useState<Job[]>([]);
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [uploading, setUploading] = useState<{ done: number; total: number } | null>(null);
  const [prelabelOnUpload, setPrelabelOnUpload] = useState(true);
  const [qaRate, setQaRate] = useState(10);
  const [failures, setFailures] = useState<{ file_name: string; detail: string }[]>([]);
  const fileRef = useRef<HTMLInputElement>(null);
  const manager = isManager(user);

  const refresh = useCallback(async () => {
    if (!manager) return;
    const [j, m] = await Promise.all([
      api<Job[]>(`/projects/${project.id}/jobs`),
      api<Metrics>(`/projects/${project.id}/metrics`),
    ]);
    setJobs(j);
    setMetrics(m);
  }, [project.id, manager]);

  useEffect(() => { void refresh().catch(() => {}); }, [refresh]);
  const running = jobs.some(j => j.status === "queued" || j.status === "running");
  useEffect(() => {
    if (!running) return;
    const t = window.setInterval(() => { void refresh().then(reload).catch(() => {}); }, 1500);
    return () => window.clearInterval(t);
  }, [running, refresh, reload]);

  async function upload(files: File[]) {
    const isImage = (f: File) => /^image\//.test(f.type) || /\.(jpe?g|png|webp|bmp|tiff?|heic|heif|avif|gif|mpo)$/i.test(f.name);
    const imgs = files.filter(isImage);
    const notImages = files.filter(f => !isImage(f)).map(f => ({ file_name: f.name, detail: "not an image file" }));
    setFailures(notImages);
    if (!imgs.length) return;
    setUploading({ done: 0, total: imgs.length });
    let created = 0, dup = 0, err = 0;
    const BATCH = 20;
    for (let i = 0; i < imgs.length; i += BATCH) {
      const form = new FormData();
      imgs.slice(i, i + BATCH).forEach(f => form.append("files", f, f.name));
      form.append("prelabel", String(prelabelOnUpload));
      try {
        const r = await api<{ results: { status: string; file_name: string; detail: string }[] }>(`/projects/${project.id}/images`, { form });
        for (const x of r.results) {
          if (x.status === "created") created++;
          else if (x.status === "duplicate") dup++;
          else { err++; setFailures(f => [...f, { file_name: x.file_name, detail: x.detail }]); }
        }
      } catch (e) {
        const batch = imgs.slice(i, i + BATCH);
        err += batch.length;
        setFailures(f => [...f, ...batch.map(b => ({ file_name: b.name, detail: errorMessage(e) }))]);
      }
      setUploading({ done: Math.min(i + BATCH, imgs.length), total: imgs.length });
    }
    setUploading(null);
    const msg = `Uploaded ${created}${dup ? `, ${dup} already in project` : ""}${err ? `, ${err} failed (see list below)` : ""}`;
    err ? toast.error(msg) : toast.info(msg);
    await reload();
    await refresh();
  }

  const c = project.status_counts;
  const tiles: [string, number, string][] = [
    ["To pre-label", c.PREPROCESSED ?? 0, ""],
    ["To review", (c.PRELABELED ?? 0) + (c.IN_REVIEW ?? 0) + (c.QA_REJECTED ?? 0), "accent"],
    ...((c.CONSENSUS ?? 0) || (c.ADJUDICATION ?? 0)
      ? [["Independent labeling", c.CONSENSUS ?? 0, ""], ["Needs decision", c.ADJUDICATION ?? 0, (c.ADJUDICATION ?? 0) ? "warn" : ""]] as [string, number, string][]
      : []),
    ["Reviewed", (c.REVIEWED ?? 0) + (c.AUTO_ACCEPTED ?? 0), ""],
    ["QA approved", c.QA_APPROVED ?? 0, "good"],
    ["Flagged", c.FLAGGED ?? 0, (c.FLAGGED ?? 0) > 0 ? "warn" : ""],
  ];

  return (
    <>
      <div className="tiles">
        {tiles.map(([label, n, cls]) => <div key={label} className={`tile ${cls}`}><div className="n">{n}</div><div className="muted small">{label}</div></div>)}
      </div>

      {manager && (
        <div className="two-col">
          <section className="card">
            <h2>Add images</h2>
            <div className={`dropzone${uploading ? " busy" : ""}`}
              onClick={() => fileRef.current?.click()}
              onDragOver={e => { e.preventDefault(); e.currentTarget.classList.add("over"); }}
              onDragLeave={e => e.currentTarget.classList.remove("over")}
              onDrop={e => { e.preventDefault(); e.currentTarget.classList.remove("over"); void upload([...e.dataTransfer.files]); }}>
              {uploading ? `Uploading ${uploading.done}/${uploading.total}…` : "Drop street images here, or click to choose"}
              <input ref={fileRef} type="file" accept="image/*,.heic,.heif" multiple hidden onChange={e => { void upload([...(e.target.files ?? [])]); e.target.value = ""; }} />
            </div>
            {failures.length > 0 && (
              <div className="upload-failures">
                <div className="row"><b className="grow">{failures.length} file{failures.length === 1 ? "" : "s"} not added</b>
                  <button type="button" className="link" onClick={() => setFailures([])}>dismiss</button></div>
                <ul>{failures.map((f, i) => <li key={i}><span className="ellipsis">{f.file_name}</span><span className="muted">{f.detail}</span></li>)}</ul>
              </div>
            )}
            <label className="check"><input type="checkbox" checked={prelabelOnUpload} onChange={e => setPrelabelOnUpload(e.target.checked)} /> Pre-label automatically after upload</label>
            <div className="row">
              <button disabled={!c.PREPROCESSED} onClick={async () => {
                try { await api(`/projects/${project.id}/prelabel`, { body: { only_new: true } }); await refresh(); }
                catch (e) { toast.error(errorMessage(e)); }
              }}>Pre-label {c.PREPROCESSED ?? 0} new image{c.PREPROCESSED === 1 ? "" : "s"}</button>
              <button className="ghost" title="Re-run the detector on unreviewed images (e.g. after a model update)" disabled={!c.PRELABELED} onClick={async () => {
                if (!confirm("Re-run pre-labeling on all unreviewed images? Existing proposals on those images are replaced.")) return;
                try { await api(`/projects/${project.id}/prelabel`, { body: { only_new: false } }); await refresh(); }
                catch (e) { toast.error(errorMessage(e)); }
              }}>Re-label unreviewed</button>
            </div>
          </section>

          <section className="card">
            <h2>Quality control</h2>
            <p className="small muted">Send a random sample of reviewed images to reviewers.</p>
            <div className="row">
              <label className="inline">Sample <input type="number" min={1} max={100} value={qaRate} onChange={e => setQaRate(Number(e.target.value))} style={{ width: 64 }} /> %</label>
              <button onClick={async () => {
                try {
                  const r = await api<{ sampled: number; qa_pending: number }>(`/projects/${project.id}/qa/sample`, { body: { rate: qaRate / 100 } });
                  toast.info(`${r.sampled} images sampled · ${r.qa_pending} waiting for QA`);
                  await refresh();
                } catch (e) { toast.error(errorMessage(e)); }
              }}>Sample for QA</button>
            </div>
            {metrics && (
              <dl className="kv small">
                <dt>QA approved / rejected</dt><dd>{metrics.qa.approved} / {metrics.qa.rejected}</dd>
                <dt>QA rejection rate</dt><dd>{pct(metrics.qa.rejection_rate)}</dd>
              </dl>
            )}
          </section>
        </div>
      )}

      {manager && jobs.length > 0 && (
        <section className="card">
          <h2>Jobs</h2>
          <table className="table">
            <thead><tr><th>Type</th><th>Status</th><th>Progress</th><th>Result</th><th>Started</th></tr></thead>
            <tbody>
              {jobs.slice(0, 8).map(j => (
                <tr key={j.id}>
                  <td>{j.type}</td>
                  <td><span className={`status j-${j.status}`}>{j.status}</span></td>
                  <td><div className="progress small"><div style={{ width: `${Math.round(j.progress * 100)}%` }} /></div></td>
                  <td className="small">{j.error ? <span className="error">{j.error}</span> : summarizeJob(j)}</td>
                  <td className="small muted">{new Date(j.created_at).toLocaleTimeString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      {manager && metrics && <MetricsPanel m={metrics} />}
    </>
  );
}

function summarizeJob(j: Job): string {
  const r = j.result as Record<string, unknown>;
  if (j.type === "prelabel" && r.images !== undefined) return `${r.images} images · ${r.boxes} boxes${r.auto_accepted ? ` · ${r.auto_accepted} auto-accepted` : ""}`;
  if (j.type === "export" && r.name) return `${r.name}: ${r.images} images · ${r.boxes} boxes`;
  return "";
}

interface Metrics {
  consensus?: { images_merged: number; mean_agreement: number | null; in_progress: number; needs_decision: number;
    per_annotator: { user: string; images: number; agreement: number }[] };
  throughput: { reviewed_last_hour: number; reviewed_last_24h: number };
  review_seconds: { mean: number | null; median: number | null };
  model: { visible_boxes: number; accepted_unchanged: number; edited: number; rejected: number; human_added: number; edit_rate: number | null; precision: number | null; recall: number | null };
  per_class: Record<string, { model_boxes?: number; edited?: number; rejected?: number; human_added?: number; edit_rate: number | null }>;
  qa: { approved: number; rejected: number; rejection_rate: number | null };
  per_annotator: { user: string; images: number; avg_review_seconds: number | null; qa_rejections: number }[];
}

const pct = (v: number | null | undefined) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);

function MetricsPanel({ m }: { m: Metrics }) {
  const classes = Object.entries(m.per_class);
  const maxBoxes = Math.max(1, ...classes.map(([, c]) => (c.model_boxes ?? 0) + (c.human_added ?? 0)));
  return (
    <section className="card">
      <h2>Metrics</h2>
      <div className="tiles compact">
        <div className="tile"><div className="n">{m.throughput.reviewed_last_hour}</div><div className="muted small">reviewed last hour</div></div>
        <div className="tile"><div className="n">{m.review_seconds.median?.toFixed(1) ?? "—"}s</div><div className="muted small">median review time</div></div>
        <div className="tile accent"><div className="n">{pct(m.model.edit_rate)}</div><div className="muted small">model edit rate ↓</div></div>
        <div className="tile"><div className="n">{pct(m.model.precision)}</div><div className="muted small">model precision</div></div>
        <div className="tile"><div className="n">{pct(m.model.recall)}</div><div className="muted small">model recall</div></div>
      </div>
      {classes.length > 0 && (
        <>
          <h3>Per class</h3>
          <table className="table">
            <thead><tr><th>Class</th><th>Boxes (model / added by people)</th><th className="num">Edited</th><th className="num">Deleted</th><th className="num">Edit rate</th></tr></thead>
            <tbody>
              {classes.map(([name, c]) => (
                <tr key={name}>
                  <td>{name}</td>
                  <td>
                    <div className="bar">
                      <div className="model" style={{ width: `${(100 * (c.model_boxes ?? 0)) / maxBoxes}%` }} title={`${c.model_boxes ?? 0} model`} />
                      <div className="human" style={{ width: `${(100 * (c.human_added ?? 0)) / maxBoxes}%` }} title={`${c.human_added ?? 0} human`} />
                    </div>
                    <span className="small muted">{c.model_boxes ?? 0} / {c.human_added ?? 0}</span>
                  </td>
                  <td className="num">{c.edited ?? 0}</td>
                  <td className="num">{c.rejected ?? 0}</td>
                  <td className="num">{pct(c.edit_rate)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}
      {m.consensus && (m.consensus.images_merged > 0 || m.consensus.in_progress > 0) && (
        <>
          <h3>Independent labeling (consensus)</h3>
          <div className="tiles compact">
            <div className="tile"><div className="n">{m.consensus.images_merged}</div><div className="muted small">images merged</div></div>
            <div className="tile accent"><div className="n">{pct(m.consensus.mean_agreement)}</div><div className="muted small">objects everyone agreed on</div></div>
            <div className="tile"><div className="n">{m.consensus.in_progress}</div><div className="muted small">still being labeled</div></div>
            <div className={`tile ${m.consensus.needs_decision ? "warn" : ""}`}><div className="n">{m.consensus.needs_decision}</div><div className="muted small">waiting for a reviewer</div></div>
          </div>
          {m.consensus.per_annotator.length > 0 && (
            <table className="table">
              <thead><tr><th>Annotator</th><th className="num">Shared images</th><th className="num">Agreement with result</th></tr></thead>
              <tbody>{m.consensus.per_annotator.map(r => (
                <tr key={r.user}><td>{r.user}</td><td className="num">{r.images}</td><td className="num">{pct(r.agreement)}</td></tr>
              ))}</tbody>
            </table>
          )}
        </>
      )}
      {m.per_annotator.length > 0 && (
        <>
          <h3>Annotators</h3>
          <table className="table">
            <thead><tr><th>User</th><th className="num">Images</th><th className="num">Avg seconds</th><th className="num">QA rejections</th></tr></thead>
            <tbody>{m.per_annotator.map(a => (
              <tr key={a.user}><td>{a.user}</td><td className="num">{a.images}</td><td className="num">{a.avg_review_seconds?.toFixed(1) ?? "—"}</td><td className="num">{a.qa_rejections}</td></tr>
            ))}</tbody>
          </table>
        </>
      )}
    </section>
  );
}

// ---------------------------------------------------------------- images
function Images({ project, user, onOpen }: { project: Project; user: User; onOpen: (id: string) => void }) {
  const [status, setStatus] = useState("");
  const [assigned, setAssigned] = useState("");
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [users, setUsers] = useState<User[]>([]);
  const [target, setTarget] = useState("");
  const [multi, setMulti] = useState<string[] | null>(null);  // people picked for independent labeling
  const manager = isManager(user);
  useEffect(() => {
    if (manager) api<User[]>("/users").then(u => { setUsers(u); setTarget(t => t || (u.find(x => x.role === "annotator")?.username ?? u[0]?.username ?? "")); }).catch(() => {});
  }, [manager]);
  const [page, setPage] = useState(0);
  const [data, setData] = useState<{ total: number; items: ImageRow[] } | null>(null);
  const toast = useToasts();
  const PAGE = 60;
  const load = useCallback(() =>
    api<{ total: number; items: ImageRow[] }>(`/projects/${project.id}/images?offset=${page * PAGE}&limit=${PAGE}${status ? `&status=${status}` : ""}${assigned ? `&assigned=${encodeURIComponent(assigned)}` : ""}`)
      .then(setData).catch(e => toast.error(errorMessage(e))), [project.id, page, status, assigned]); // eslint-disable-line react-hooks/exhaustive-deps

  const toggle = (id: string) => setSelected(s => { const n = new Set(s); n.has(id) ? n.delete(id) : n.add(id); return n; });
  async function assignSelected(to: string | null) {
    const image_ids = [...selected];
    try {
      if (to) {
        const r = await api<{ assigned: number }>(`/projects/${project.id}/assignments`, { body: { user: to, image_ids, reassign: true } });
        const skipped = image_ids.length - r.assigned;
        toast.info(`Assigned ${r.assigned} to ${to}${skipped ? ` · ${skipped} skipped (already theirs, finished, or open in someone's editor)` : ""}`);
      } else {
        const r = await api<{ unassigned: number }>(`/projects/${project.id}/assignments/release`, { body: { image_ids } });
        toast.info(`Returned ${r.unassigned} to the shared queue`);
      }
      setSelected(new Set());
      void load();
    } catch (e) { toast.error(errorMessage(e)); }
  }

  async function consensusSelected() {
    if (!multi || multi.length < 2) { toast.error("Pick at least 2 annotators"); return; }
    try {
      const r = await api<{ images: number }>(`/projects/${project.id}/consensus`, { body: { users: multi, image_ids: [...selected] } });
      const skipped = selected.size - r.images;
      toast.info(`${r.images} image${r.images === 1 ? "" : "s"} will be labeled independently by ${multi.join(", ")}` +
        (skipped ? ` · ${skipped} skipped (only pre-labeled images nobody is working on can be used)` : ""));
      setSelected(new Set()); setMulti(null);
      void load();
    } catch (e) { toast.error(errorMessage(e)); }
  }
  useEffect(() => { void load(); }, [load]);

  return (
    <section>
      <div className="row">
        <select value={status} onChange={e => { setStatus(e.target.value); setPage(0); }}>
          <option value="">All statuses</option>
          {STATUSES.map(s => <option key={s} value={s}>{statusLabel(s)} {project.status_counts[s] ? `(${project.status_counts[s]})` : ""}</option>)}
        </select>
        <select value={assigned} onChange={e => { setAssigned(e.target.value); setPage(0); setSelected(new Set()); }}>
          <option value="">Anyone</option>
          <option value="me">Assigned to me</option>
          {manager && <option value="none">Unassigned</option>}
          {manager && users.map(u => <option key={u.id} value={u.username}>Assigned to {u.username}</option>)}
        </select>
        <div className="grow" />
        {manager && data && data.items.length > 0 && (
          <button className="ghost" onClick={() => setSelected(selected.size ? new Set() : new Set(data.items.map(i => i.id)))}>
            {selected.size ? "Clear selection" : "Select page"}
          </button>
        )}
        {data && <span className="muted small">{data.total} images</span>}
        <button className="ghost" disabled={page === 0} onClick={() => setPage(p => p - 1)}>‹</button>
        <button className="ghost" disabled={!data || (page + 1) * PAGE >= data.total} onClick={() => setPage(p => p + 1)}>›</button>
      </div>
      {manager && selected.size > 0 && (
        <div className="selection-bar">
          <b>{selected.size} selected</b>
          <span className="muted">Assign to</span>
          <select value={target} onChange={e => setTarget(e.target.value)}>
            {users.map(u => <option key={u.id} value={u.username}>{u.username} ({u.role})</option>)}
          </select>
          <button className="primary" disabled={!target} onClick={() => void assignSelected(target)}>Assign</button>
          <button onClick={() => void assignSelected(null)}>Unassign</button>
          <span className="sep" />
          {multi === null ? (
            <button onClick={() => setMulti([])}>Assign to several people…</button>
          ) : (
            <>
              <span className="muted">Label independently by</span>
              <PeoplePicker users={users} value={multi} onChange={setMulti} />
              <button className="primary" disabled={multi.length < 2 || multi.length > 5} onClick={() => void consensusSelected()}>
                Assign to {multi.length || "…"}
              </button>
              <button className="ghost" onClick={() => setMulti(null)}>Cancel</button>
            </>
          )}
        </div>
      )}
      <div className="thumb-grid">
        {data?.items.map(im => (
          <div key={im.id} className={`thumb${selected.has(im.id) ? " selected" : ""}`}>
            {manager && (
              <label className="pick" title="Select">
                <input type="checkbox" checked={selected.has(im.id)} onChange={() => toggle(im.id)} />
              </label>
            )}
            <button className="img" onClick={() => onOpen(im.id)} title="Open in editor">
              {im.thumb_url ? <img src={im.thumb_url} alt={im.file_name} loading="lazy" /> : <div className="ph" />}
            </button>
            <div className="ellipsis small" title={im.file_name}>{im.file_name}</div>
            <div className="row small">
              <span className={`status s-${im.status}`}>{statusLabel(im.status)}</span>
              {im.agreement != null && <span className="status" title="Share of objects all annotators agreed on">{Math.round(im.agreement * 100)}% agree</span>}
              {im.qa_pending && <span className="status s-QA">qa</span>}
              {im.near_duplicate_of && <span className="status s-dup" title="Near-duplicate of another image">dup</span>}
            </div>
            {im.assigned_to && <div className="small muted ellipsis">→ {im.assigned_to}</div>}
            {im.status === "FLAGGED" && (
              <div className="small">
                <span className="muted">{im.flag_reason}</span>
                {isManager(user) && (
                  <span className="row">
                    <button className="link" onClick={async () => { await api(`/images/${im.id}/unflag`, { body: { action: "requeue" } }); void load(); }}>requeue</button>
                    <button className="link" onClick={async () => { await api(`/images/${im.id}/unflag`, { body: { action: "skip" } }); void load(); }}>skip</button>
                  </span>
                )}
              </div>
            )}
          </div>
        ))}
      </div>
      {data && data.items.length === 0 && <p className="muted">No images{status ? " with this status" : ""}.</p>}
    </section>
  );
}

// ---------------------------------------------------------------- team / assignments
function Team({ project, user, reload }: { project: Project; user: User; reload: () => Promise<void> }) {
  const toast = useToasts();
  const [data, setData] = useState<Assignments | null>(null);
  const [newUser, setNewUser] = useState({ username: "", password: "", role: "annotator" });
  const [boardKey, setBoardKey] = useState(0);  // bump to make the board reload
  const load = useCallback(() => api<Assignments>(`/projects/${project.id}/assignments`).then(setData)
    .catch(e => toast.error(errorMessage(e))), [project.id]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { void load(); }, [load]);
  const changed = async () => { await load(); await reload(); setBoardKey(k => k + 1); };

  async function setMode(mode: "pool" | "assigned_only") {
    const prev = data?.queue_mode;
    setData(d => (d ? { ...d, queue_mode: mode } : d)); // update the switch immediately
    try {
      await api(`/projects/${project.id}`, { method: "PATCH", body: { settings: { queue_mode: mode } } });
      await reload();
      toast.info(mode === "assigned_only" ? "Annotators now only get images assigned to them" : "Annotators can take any unassigned image");
    } catch (e) {
      if (prev) setData(d => (d ? { ...d, queue_mode: prev } : d));
      toast.error(errorMessage(e));
    }
  }

  if (!data) return null;
  const workers = data.users.filter(u => u.role !== "admin" || u.assigned_total > 0 || u.consensus_todo > 0 || u.consensus_done > 0);

  return (
    <>
      <AssignmentBoard key={boardKey} project={project} people={data.users.map(u => ({ username: u.user, role: u.role }))} onChanged={changed} />

      <div className="two-col">
        <section className="card">
          <h2>Team</h2>
          <table className="table">
            <thead><tr><th>User</th><th>Role</th><th>Progress</th><th className="num">To do</th><th className="num">Done</th>
              <th className="num" title="Images this person labels alongside others">Shared</th>
              <th className="num" title="How often this person's boxes matched the agreed result">Agreement</th></tr></thead>
            <tbody>
              {workers.map(u => (
                <tr key={u.user}>
                  <td>{u.user}</td>
                  <td className="muted">{u.role}</td>
                  <td><div className="progress"><div style={{ width: u.assigned_total ? `${(100 * u.done) / u.assigned_total}%` : 0 }} /></div></td>
                  <td className="num">{u.remaining}</td>
                  <td className="num">{u.done}</td>
                  <td className="num">{u.consensus_todo || ""}</td>
                  <td className="num">{u.consensus_agreement != null ? `${Math.round(u.consensus_agreement * 100)}%` : ""}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="small muted">{data.unassigned} unfinished image{data.unassigned === 1 ? "" : "s"} not assigned to anyone.</p>
        </section>

        <section className="card">
          <h2>Who gets which images</h2>
          <label className="radio">
            <input type="radio" name="qm" checked={data.queue_mode === "pool"} onChange={() => void setMode("pool")} />
            <span><b>Shared queue</b><br /><span className="small muted">Annotators get their assigned images first, then anything unassigned.</span></span>
          </label>
          <label className="radio">
            <input type="radio" name="qm" checked={data.queue_mode === "assigned_only"} onChange={() => void setMode("assigned_only")} />
            <span><b>Assigned only</b><br /><span className="small muted">Annotators only see images assigned to them. Good for onboarding new annotators with a small trial batch.</span></span>
          </label>
          <p className="small muted">An image assigned to one person is never given to anyone else. Images given to several people are labeled by each of them separately and merged; disagreements go to a reviewer. QA rejections go back to whoever made them.</p>
        </section>
      </div>

      {user.role === "admin" && (
        <form className="card" onSubmit={async e => {
          e.preventDefault();
          const username = newUser.username.trim();
          if (!username || newUser.password.length < 8) { toast.error("Username and a password of at least 8 characters are required"); return; }
          try {
            await api("/users", { body: { username, password: newUser.password, role: newUser.role } });
            toast.info(`Created ${username}. Select images above to give them work.`);
            setNewUser({ username: "", password: "", role: "annotator" });
            await changed();
          } catch (ex) { toast.error(errorMessage(ex)); }
        }}>
          <h2>Add a new annotator</h2>
          <p className="small muted">Creates the account in this organization. Share the username and password with them, then assign images above.</p>
          <div className="row">
            <input placeholder="username" value={newUser.username} onChange={e => setNewUser({ ...newUser, username: e.target.value })} autoComplete="off" />
            <input placeholder="password" type="password" value={newUser.password} onChange={e => setNewUser({ ...newUser, password: e.target.value })} autoComplete="new-password" />
            <select value={newUser.role} onChange={e => setNewUser({ ...newUser, role: e.target.value })}>
              <option value="annotator">annotator</option>
              <option value="reviewer">reviewer</option>
            </select>
            <button className="primary" type="submit">Create</button>
          </div>
        </form>
      )}
    </>
  );
}

// ---------------------------------------------------------------- assignment board
interface BoardRow extends ImageRow {
  annotators: { user: string; kind: "assigned" | "shared"; status: string; agreement?: number | null }[];
}

const PERSON_STATUS: Record<string, string> = { todo: "not started", in_progress: "working", submitted: "finished", done: "finished" };

function AssignmentBoard({ project, people, onChanged }: {
  project: Project; people: { username: string; role: string }[]; onChanged: () => Promise<void>;
}) {
  const toast = useToasts();
  const PAGE = 50;
  const [status, setStatus] = useState("unfinished");
  const [who, setWho] = useState("");
  const [page, setPage] = useState(0);
  const [rows, setRows] = useState<{ total: number; items: BoardRow[] } | null>(null);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [allMatching, setAllMatching] = useState(false);  // selection = every image matching the filter
  const [picked, setPicked] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);

  const params = `${status ? `&status=${status}` : ""}${who ? `&assigned=${encodeURIComponent(who)}` : ""}`;
  const load = useCallback(() => api<{ total: number; items: BoardRow[] }>(
    `/projects/${project.id}/images?offset=${page * PAGE}&limit=${PAGE}${params}`).then(setRows)
    .catch(e => toast.error(errorMessage(e))), [project.id, page, params]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { void load(); }, [load]);
  const resetSelection = () => { setSelected(new Set()); setAllMatching(false); };

  const pageIds = rows?.items.map(r => r.id) ?? [];
  const pageAllSelected = pageIds.length > 0 && pageIds.every(id => selected.has(id));
  const count = allMatching ? rows?.total ?? 0 : selected.size;
  const toggle = (id: string) => { setAllMatching(false); setSelected(s => { const n = new Set(s); n.has(id) ? n.delete(id) : n.add(id); return n; }); };

  async function apply() {
    setBusy(true);
    try {
      const ids = allMatching
        ? (await api<{ ids: string[] }>(`/projects/${project.id}/images?ids_only=true${params}`)).ids
        : [...selected];
      const r = await api<{ updated: number; skipped: Record<string, number> }>(
        `/projects/${project.id}/assignments/set`, { body: { image_ids: ids, users: picked } });
      const what = picked.length === 0 ? "returned to the shared queue"
        : picked.length === 1 ? `assigned to ${picked[0]}` : `shared by ${picked.join(", ")}`;
      const skipped = Object.entries(r.skipped).map(([why, n]) => `${n} ${why}`).join(", ");
      toast.info(`${r.updated} image${r.updated === 1 ? "" : "s"} ${what}${skipped ? ` · skipped: ${skipped}` : ""}`);
      resetSelection(); setPicked([]);
      await load(); await onChanged();
    } catch (e) { toast.error(errorMessage(e)); }
    finally { setBusy(false); }
  }

  const actionLabel = picked.length === 0 ? "Unassign" : picked.length === 1 ? `Assign to ${picked[0]}` : `Assign to ${picked.length} people`;
  const hint = picked.length === 0 ? "No one picked: the images go back to the shared queue."
    : picked.length === 1 ? "Replaces any current assignment."
    : picked.length > 5 ? "At most 5 people can share an image."
    : "Each person labels separately; results are merged and disagreements go to a reviewer. People already on an image keep their work.";

  return (
    <section className="card board">
      <div className="row">
        <h2 className="grow">Image assignments</h2>
        <select value={status} onChange={e => { setStatus(e.target.value); setPage(0); resetSelection(); }} aria-label="Status filter">
          <option value="unfinished">Not finished</option>
          <option value="">All images</option>
          {STATUSES.map(s => <option key={s} value={s}>{statusLabel(s)}</option>)}
        </select>
        <select value={who} onChange={e => { setWho(e.target.value); setPage(0); resetSelection(); }} aria-label="Assignee filter">
          <option value="">Anyone</option>
          <option value="none">Unassigned</option>
          {people.map(p => <option key={p.username} value={p.username}>{p.username}</option>)}
        </select>
        {rows && <span className="muted small">{rows.total} image{rows.total === 1 ? "" : "s"}</span>}
        <button className="ghost" disabled={page === 0} onClick={() => setPage(p => p - 1)} aria-label="Previous page">‹</button>
        <button className="ghost" disabled={!rows || (page + 1) * PAGE >= rows.total} onClick={() => setPage(p => p + 1)} aria-label="Next page">›</button>
      </div>

      {count > 0 && (
        <div className="selection-bar">
          <b>{count} selected</b>
          {!allMatching && pageAllSelected && rows && rows.total > pageIds.length && (
            <button className="link" onClick={() => setAllMatching(true)}>Select all {rows.total} matching</button>
          )}
          <button className="link" onClick={resetSelection}>Clear</button>
          <span className="sep" />
          <span className="muted">Assign to</span>
          <PeoplePicker users={people} value={picked} onChange={setPicked} />
          <button className="primary" disabled={busy || picked.length > 5} onClick={() => void apply()}>{busy ? "Saving…" : actionLabel}</button>
          <span className="small muted hint-line">{hint}</span>
        </div>
      )}

      <div className="table-scroll">
        <table className="table board-table">
          <thead>
            <tr>
              <th className="check">
                <input type="checkbox" aria-label="Select page" checked={pageAllSelected}
                  onChange={() => { setAllMatching(false); setSelected(pageAllSelected ? new Set() : new Set(pageIds)); }} />
              </th>
              <th>Image</th><th>Status</th><th>Assigned to</th>
            </tr>
          </thead>
          <tbody>
            {rows?.items.map(r => (
              <tr key={r.id} className={selected.has(r.id) || allMatching ? "sel" : ""} onClick={() => toggle(r.id)}>
                <td className="check"><input type="checkbox" checked={selected.has(r.id) || allMatching} onChange={() => toggle(r.id)} onClick={e => e.stopPropagation()} aria-label={`Select ${r.file_name}`} /></td>
                <td>
                  <div className="row nowrap">
                    {r.thumb_url ? <img className="mini" src={r.thumb_url} alt="" loading="lazy" /> : <span className="mini" />}
                    <span className="ellipsis" title={r.file_name}>{r.file_name}</span>
                  </div>
                </td>
                <td>
                  <span className={`status s-${r.status}`}>{statusLabel(r.status)}</span>
                  {r.agreement != null && <span className="muted small"> · {Math.round(r.agreement * 100)}% agree</span>}
                </td>
                <td>
                  {r.annotators.length === 0 ? <span className="muted small">— shared queue</span> : (
                    <div className="people">
                      {r.annotators.map(p => (
                        <span key={p.user} className={`person ${p.kind} p-${p.status}`} title={`${p.user}: ${PERSON_STATUS[p.status] ?? p.status}${p.kind === "shared" ? " (labels separately)" : ""}`}>
                          {p.user}{p.kind === "shared" && <i>{p.status === "submitted" ? "✓" : p.status === "in_progress" ? "…" : ""}</i>}
                        </span>
                      ))}
                    </div>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {rows && rows.items.length === 0 && <p className="muted">No images match these filters.</p>}
    </section>
  );
}

// ---------------------------------------------------------------- export
function Export({ project }: { project: Project }) {
  const toast = useToasts();
  const [versions, setVersions] = useState<DatasetVersion[]>([]);
  const [form, setForm] = useState({ format: "coco", include_images: true, train: 80, val: 10, test: 10, seed: 42, group_by: "", exclude_difficult: false, name: "" });
  const [job, setJob] = useState<Job | null>(null);
  const load = () => api<DatasetVersion[]>(`/projects/${project.id}/exports`).then(setVersions).catch(() => {});
  useEffect(() => { void load(); }, []); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (!job || job.status === "done" || job.status === "failed") return;
    const t = window.setTimeout(async () => {
      const j = await api<Job>(`/jobs/${job.id}`);
      setJob(j);
      if (j.status === "done") { toast.info(`Export ${summarizeJob(j)}`); void load(); }
      if (j.status === "failed") toast.error(`Export failed: ${j.error}`);
    }, 800);
    return () => window.clearTimeout(t);
  }, [job]); // eslint-disable-line react-hooks/exhaustive-deps

  const c = project.status_counts;
  const approved = (c.REVIEWED ?? 0) + (c.QA_APPROVED ?? 0) + (c.AUTO_ACCEPTED ?? 0);

  return (
    <div className="two-col">
      <form className="card" onSubmit={async e => {
        e.preventDefault();
        try {
          const r = await api<{ job_id: string }>(`/projects/${project.id}/exports`, { body: {
            format: form.format, include_images: form.include_images, seed: form.seed,
            split: { train: form.train / 100, val: form.val / 100, test: form.test / 100 },
            group_by: form.group_by || null, exclude_difficult: form.exclude_difficult, name: form.name || null,
          } });
          setJob({ id: r.job_id, status: "queued" } as Job);
        } catch (ex) { toast.error(errorMessage(ex)); }
      }}>
        <h2>New export</h2>
        <p className="small muted">{approved} approved images (reviewed, auto-accepted or QA-approved) will be exported. Only accepted boxes are included.</p>
        <div className="chips">
          {["coco", "yolo", "voc", "csv"].map(f => <button type="button" key={f} className={form.format === f ? "active" : ""} onClick={() => setForm({ ...form, format: f })}>{f.toUpperCase()}</button>)}
        </div>
        <div className="row">
          {(["train", "val", "test"] as const).map(s => (
            <label key={s} className="inline">{s} <input type="number" min={0} max={100} value={form[s]} onChange={e => setForm({ ...form, [s]: Number(e.target.value) })} style={{ width: 60 }} />%</label>
          ))}
        </div>
        <label className="inline">Keep together by metadata key <input placeholder="e.g. sequence" value={form.group_by} onChange={e => setForm({ ...form, group_by: e.target.value })} /></label>
        <label className="inline">Seed <input type="number" value={form.seed} onChange={e => setForm({ ...form, seed: Number(e.target.value) })} style={{ width: 80 }} /></label>
        <label className="inline">Version name <input placeholder="auto (v1, v2…)" value={form.name} onChange={e => setForm({ ...form, name: e.target.value })} /></label>
        <label className="check"><input type="checkbox" checked={form.include_images} onChange={e => setForm({ ...form, include_images: e.target.checked })} /> Include image files</label>
        <label className="check"><input type="checkbox" checked={form.exclude_difficult} onChange={e => setForm({ ...form, exclude_difficult: e.target.checked })} /> Leave out boxes marked difficult</label>
        <div className="row">
          <button className="primary" type="submit" disabled={!approved || (!!job && job.status !== "done" && job.status !== "failed")}>Export</button>
          {job && job.status !== "done" && job.status !== "failed" && <span className="muted small">Exporting…</span>}
        </div>
      </form>

      <section className="card">
        <h2>Dataset versions</h2>
        {versions.length === 0 && <p className="muted small">No exports yet.</p>}
        <ul className="versions">
          {versions.map(v => (
            <li key={v.id}>
              <div className="row">
                <b>{v.name}</b><span className="status">{v.format}</span>
                <span className="muted small grow">{new Date(v.created_at).toLocaleString()}</span>
                <button className="ghost" onClick={() => download(v.download_url, `${v.name}.zip`).catch(e => toast.error(errorMessage(e)))}>Download</button>
              </div>
              <div className="small muted">
                {v.stats.images} images · {v.stats.boxes} boxes · {Object.entries(v.stats.per_split).map(([k, n]) => `${k} ${n}`).join(" / ")}
              </div>
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}

// ---------------------------------------------------------------- settings
function Settings({ project, reload }: { project: Project; reload: () => Promise<void> }) {
  const toast = useToasts();
  const [s, setS] = useState(project.settings);
  const [detectors, setDetectors] = useState<string[]>([]);
  useEffect(() => { api<{ available: string[] }>("/detectors").then(d => setDetectors(d.available)).catch(() => {}); }, []);
  const num = (v: string) => Math.max(0, Math.min(1, Number(v)));

  return (
    <div className="two-col">
      <form className="card" onSubmit={async e => {
        e.preventDefault();
        try { await api(`/projects/${project.id}`, { method: "PATCH", body: { settings: s } }); await reload(); toast.info("Settings saved"); }
        catch (ex) { toast.error(errorMessage(ex)); }
      }}>
        <h2>Pre-labeling</h2>
        <label className="inline">Detector
          <select value={s.detector} onChange={e => setS({ ...s, detector: e.target.value })}>{detectors.map(d => <option key={d}>{d}</option>)}</select>
        </label>
        <p className="small muted">yolo: fast, COCO classes · yolo_world: text prompts, finds tree/pole/signs · ensemble: both, fused</p>
        <h3>Confidence bands</h3>
        <label className="inline">High (pre-accepted) ≥ <input type="number" step={0.05} value={s.bands.high} onChange={e => setS({ ...s, bands: { ...s.bands, high: num(e.target.value) } })} /></label>
        <label className="inline">Medium (needs confirm) ≥ <input type="number" step={0.05} value={s.bands.medium} onChange={e => setS({ ...s, bands: { ...s.bands, medium: num(e.target.value) } })} /></label>
        <label className="inline">Low (hidden suggestion) ≥ <input type="number" step={0.05} value={s.low_threshold} onChange={e => setS({ ...s, low_threshold: num(e.target.value) })} /></label>
        <h3>Auto-accept</h3>
        <label className="check"><input type="checkbox" checked={s.auto_accept.enabled} onChange={e => setS({ ...s, auto_accept: { ...s.auto_accept, enabled: e.target.checked } })} /> Skip human review when every box is high confidence</label>
        <label className="inline">Still send to QA <input type="number" min={0} max={100} value={Math.round(s.auto_accept.qa_sample_rate * 100)} onChange={e => setS({ ...s, auto_accept: { ...s.auto_accept, qa_sample_rate: Number(e.target.value) / 100 } })} style={{ width: 60 }} />%</label>
        <h3>Checks</h3>
        <label className="inline">Minimum box size (px) <input type="number" min={1} value={s.min_box_size} onChange={e => setS({ ...s, min_box_size: Number(e.target.value) })} style={{ width: 70 }} /></label>
        <label className="check"><input type="checkbox" checked={s.rider_heuristic} onChange={e => setS({ ...s, rider_heuristic: e.target.checked })} /> Relabel a person on a bicycle/motorcycle as rider</label>
        <div className="row"><button className="primary" type="submit">Save settings</button></div>
      </form>

      <section className="card">
        <h2>Classes</h2>
        <table className="table">
          <thead><tr><th>Class</th><th>Key</th><th>Maps from detector</th><th>Overrides</th></tr></thead>
          <tbody>
            {project.categories.map(c => (
              <tr key={c.id}>
                <td><span className="swatch" style={{ background: c.color }} /> {c.name}</td>
                <td>{c.hotkey ?? ""}</td>
                <td className="small muted">{[...c.aliases, c.prompt].filter((v, i, a) => v && a.indexOf(v) === i).join(", ")}</td>
                <td className="small muted">{Object.entries(c.thresholds).map(([k, v]) => `${k} ${v}`).join(", ")}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <AddCategory project={project} reload={reload} />
      </section>
    </div>
  );
}

function AddCategory({ project, reload }: { project: Project; reload: () => Promise<void> }) {
  const toast = useToasts();
  const [name, setName] = useState("");
  const [color, setColor] = useState("#56B4E9");
  return (
    <form className="row" onSubmit={async e => {
      e.preventDefault();
      const n = name.trim().toLowerCase().replace(/\s+/g, "_");
      if (!n) return;
      try {
        await api(`/projects/${project.id}/categories`, { body: { name: n, color, prompt: n.replace(/_/g, " ") } });
        setName(""); await reload();
      } catch (ex) { toast.error(errorMessage(ex)); }
    }}>
      <input placeholder="New class, e.g. scooter" value={name} onChange={e => setName(e.target.value)} />
      <input type="color" value={color} onChange={e => setColor(e.target.value)} />
      <button type="submit">Add class</button>
    </form>
  );
}
