import { useEffect, useState } from "react";
import { api, errorMessage } from "../api";
import { useToasts } from "../components/Toasts";
import type { Project, User } from "../types";

const isManager = (u: User) => u.role === "admin" || u.role === "manager";

export function Projects({ user, onOpen }: { user: User; onOpen: (id: string) => void }) {
  const [projects, setProjects] = useState<Project[] | null>(null);
  const [name, setName] = useState("");
  const [detector, setDetector] = useState("");
  const [detectors, setDetectors] = useState<string[]>([]);
  const toast = useToasts();

  const load = () => api<Project[]>("/projects").then(setProjects).catch(e => toast.error(errorMessage(e)));
  useEffect(() => {
    void load();
    api<{ available: string[]; default: string }>("/detectors").then(d => { setDetectors(d.available); setDetector(d.default); }).catch(() => {});
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="page">
      <h1>Projects</h1>
      {isManager(user) && (
        <form className="card row" onSubmit={async e => {
          e.preventDefault();
          if (!name.trim()) return;
          try {
            const p = await api<Project>("/projects", { body: { name: name.trim(), settings: { detector } } });
            setName("");
            onOpen(p.id);
          } catch (ex) { toast.error(errorMessage(ex)); }
        }}>
          <input placeholder="New project name, e.g. SF Streets" value={name} onChange={e => setName(e.target.value)} className="grow" />
          <label className="inline">Detector
            <select value={detector} onChange={e => setDetector(e.target.value)}>
              {detectors.map(d => <option key={d}>{d}</option>)}
            </select>
          </label>
          <button className="primary" type="submit">Create</button>
        </form>
      )}
      {projects === null ? <p className="muted">Loading…</p> : projects.length === 0 ? (
        <p className="muted">No projects yet.{isManager(user) ? " Create one above." : " Ask a manager to create one."}</p>
      ) : (
        <div className="project-grid">
          {projects.map(p => {
            const c = p.status_counts;
            const total = Object.values(c).reduce((a, b) => a + b, 0);
            const done = (c.REVIEWED ?? 0) + (c.QA_APPROVED ?? 0) + (c.AUTO_ACCEPTED ?? 0);
            const todo = (c.PRELABELED ?? 0) + (c.QA_REJECTED ?? 0) + (c.IN_REVIEW ?? 0);
            return (
              <button key={p.id} className="card project" onClick={() => onOpen(p.id)}>
                <h2>{p.name}</h2>
                <div className="progress"><div style={{ width: total ? `${(100 * done) / total}%` : 0 }} /></div>
                <div className="row small muted"><span>{done}/{total} approved</span><span>{todo} to review</span></div>
                <div className="small muted">{p.categories.length} classes · {p.settings.detector}</div>
                {!!p.assigned_to_me && <div className="assigned-badge">{p.assigned_to_me} image{p.assigned_to_me === 1 ? "" : "s"} assigned to you</div>}
              </button>
            );
          })}
        </div>
      )}
      {user.role === "admin" && <UsersAdmin orgName={user.org?.name ?? "your organization"} />}
    </div>
  );
}

function UsersAdmin({ orgName }: { orgName: string }) {
  const [users, setUsers] = useState<User[]>([]);
  const [form, setForm] = useState({ username: "", password: "", role: "annotator" });
  const toast = useToasts();
  const load = () => api<User[]>("/users").then(setUsers).catch(() => {});
  useEffect(() => { void load(); }, []);
  return (
    <section className="card">
      <h2>People in {orgName}</h2>
      <p className="small muted">You are this organization's admin. Add annotators (they review images) and reviewers (they do QA). They can only see this organization's projects.</p>
      <table className="table">
        <thead><tr><th>User</th><th>Role</th></tr></thead>
        <tbody>{users.map(u => <tr key={u.id}><td>{u.username}</td><td>{u.role}</td></tr>)}</tbody>
      </table>
      <form className="row" onSubmit={async e => {
        e.preventDefault();
        if (form.password.length < 8) { toast.error("Password must be at least 8 characters"); return; }
        try { await api("/users", { body: form }); setForm({ username: "", password: "", role: "annotator" }); void load(); toast.info("User created"); }
        catch (ex) { toast.error(errorMessage(ex)); }
      }}>
        <input placeholder="username" value={form.username} onChange={e => setForm({ ...form, username: e.target.value })} />
        <input placeholder="password" type="password" value={form.password} onChange={e => setForm({ ...form, password: e.target.value })} />
        <select value={form.role} onChange={e => setForm({ ...form, role: e.target.value })}>
          {["annotator", "reviewer"].map(r => <option key={r}>{r}</option>)}
        </select>
        <button type="submit">Add user</button>
      </form>
    </section>
  );
}
