import { useState } from "react";
import { api, errorMessage, setToken } from "../api";
import type { User } from "../types";

export function Login({ onLogin }: { onLogin: (u: User) => void }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [err, setErr] = useState("");
  return (
    <div className="login">
      <form className="card" onSubmit={async e => {
        e.preventDefault();
        setErr("");
        try {
          const r = await api<{ token: string; user: User }>("/auth/login", { body: { username, password } });
          setToken(r.token);
          onLogin(r.user);
        } catch (ex) { setErr(errorMessage(ex)); }
      }}>
        <h1>Street Annotator</h1>
        <p className="muted">Review auto-detected street objects, fix what's wrong, export.</p>
        <label>Username<input autoFocus value={username} onChange={e => setUsername(e.target.value)} autoComplete="username" /></label>
        <label>Password<input type="password" value={password} onChange={e => setPassword(e.target.value)} autoComplete="current-password" /></label>
        {err && <p className="error">{err}</p>}
        <button className="primary" type="submit">Sign in</button>
        <p className="small muted center">New here? <a href="#/register">Create an organization</a></p>
      </form>
    </div>
  );
}
