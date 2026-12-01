import { useCallback, useEffect, useState } from "react";
import { api, hasToken, setToken, setUnauthorizedHandler } from "./api";
import { Toasts } from "./components/Toasts";
import { Annotate } from "./pages/Annotate";
import { Login } from "./pages/Login";
import { ProjectDetail } from "./pages/ProjectDetail";
import { Projects } from "./pages/Projects";
import type { Project, User } from "./types";

/** Hash routes: #/projects · #/projects/:id · #/annotate/:id[?image=..] · #/qa/:id */
function parseHash() {
  const [path, query] = window.location.hash.replace(/^#/, "").split("?");
  const parts = path.split("/").filter(Boolean);
  return { parts, params: new URLSearchParams(query ?? "") };
}
const go = (h: string) => { window.location.hash = h; };

export function App() {
  const [user, setUser] = useState<User | null>(null);
  const [checking, setChecking] = useState(hasToken());
  const [route, setRoute] = useState(parseHash);

  useEffect(() => {
    const on = () => setRoute(parseHash());
    window.addEventListener("hashchange", on);
    setUnauthorizedHandler(() => setUser(null));
    if (hasToken()) api<User>("/auth/me").then(setUser).catch(() => setToken(null)).finally(() => setChecking(false));
    return () => window.removeEventListener("hashchange", on);
  }, []);

  if (checking) return null;
  if (!user) return <><Login onLogin={setUser} /><Toasts /></>;

  const [section, projectId] = route.parts;
  return (
    <>
      {section !== "annotate" && section !== "qa" && (
        <header className="appbar">
          <a href="#/projects" className="brand">Street Annotator</a>
          <div className="grow" />
          <span className="muted small">{user.username} · {user.role}</span>
          <button className="ghost" onClick={() => { setToken(null); setUser(null); }}>Sign out</button>
        </header>
      )}
      {projectId ? (
        <ProjectRoute key={`${section}/${projectId}/${route.params.get("image") ?? ""}`} id={projectId} section={section} user={user} imageId={route.params.get("image")} />
      ) : (
        <Projects user={user} onOpen={id => go(`/projects/${id}`)} />
      )}
      <Toasts />
    </>
  );
}

function ProjectRoute({ id, section, user, imageId }: { id: string; section: string; user: User; imageId: string | null }) {
  const [project, setProject] = useState<Project | null>(null);
  const [err, setErr] = useState("");
  const reload = useCallback(() => api<Project>(`/projects/${id}`).then(setProject).catch(e => setErr(String(e.message ?? e))), [id]);
  useEffect(() => { void reload(); }, [reload]);
  if (err) return <div className="page"><p className="error">{err}</p><a href="#/projects">Back to projects</a></div>;
  if (!project) return null;
  if (section === "annotate" || section === "qa") {
    return <Annotate project={project} mode={section === "qa" ? "qa" : "review"} initialImageId={imageId}
      onExit={() => go(`/projects/${id}`)} />;
  }
  return (
    <ProjectDetail project={project} user={user} reload={reload}
      onBack={() => go("/projects")}
      onAnnotate={img => go(`/annotate/${id}${img ? `?image=${img}` : ""}`)}
      onQA={() => go(`/qa/${id}`)} />
  );
}
