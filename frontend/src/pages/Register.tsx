import { useState } from "react";
import { api, ApiError, errorMessage, setToken } from "../api";
import type { User } from "../types";

type Field = "org_name" | "email" | "admin_name" | "password" | "confirm";

export function Register({ onRegistered }: { onRegistered: (u: User) => void }) {
  const [f, setF] = useState({ org_name: "", email: "", admin_name: "", password: "", confirm: "" });
  const [errors, setErrors] = useState<Partial<Record<Field, string>>>({});
  const [formErr, setFormErr] = useState("");
  const [busy, setBusy] = useState(false);
  const set = (k: Field) => (e: React.ChangeEvent<HTMLInputElement>) => { setF({ ...f, [k]: e.target.value }); setErrors({ ...errors, [k]: undefined }); };

  function validate(): boolean {
    const e: Partial<Record<Field, string>> = {};
    if (f.org_name.trim().length < 2) e.org_name = "Enter your organization's name";
    if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(f.email.trim())) e.email = "Enter a valid email address";
    if (!/^[A-Za-z0-9][A-Za-z0-9._-]{1,63}$/.test(f.admin_name.trim())) e.admin_name = "2–64 characters: letters, numbers, . _ -";
    if (f.password.length < 10) e.password = "At least 10 characters";
    if (f.confirm !== f.password) e.confirm = "Passwords don't match";
    setErrors(e);
    return Object.keys(e).length === 0;
  }

  return (
    <div className="login">
      <form className="card register" noValidate onSubmit={async e => {
        e.preventDefault();
        setFormErr("");
        if (!validate()) return;
        setBusy(true);
        try {
          const r = await api<{ token: string; user: User }>("/auth/register", { body: {
            org_name: f.org_name.trim(), email: f.email.trim(), admin_name: f.admin_name.trim(), password: f.password } });
          setToken(r.token);
          window.location.hash = "/projects";
          onRegistered(r.user);
        } catch (ex) {
          const d = ex instanceof ApiError ? ex.detail as { field?: Field; message?: string } : null;
          if (d && typeof d === "object" && d.field) setErrors({ [d.field]: d.message });
          else setFormErr(errorMessage(ex));
        } finally { setBusy(false); }
      }}>
        <h1>Create an organization</h1>
        <p className="muted">You'll be its admin and can add annotators afterwards. Your organization's projects and images are only visible to its members.</p>
        <label>Organization name
          <input autoFocus value={f.org_name} onChange={set("org_name")} autoComplete="organization" aria-invalid={!!errors.org_name} />
          {errors.org_name && <span className="field-error">{errors.org_name}</span>}
        </label>
        <label>Email
          <input type="email" value={f.email} onChange={set("email")} autoComplete="email" aria-invalid={!!errors.email} />
          {errors.email && <span className="field-error">{errors.email}</span>}
        </label>
        <label>Admin name <span className="hint">you'll sign in with this</span>
          <input value={f.admin_name} onChange={set("admin_name")} autoComplete="username" aria-invalid={!!errors.admin_name} />
          {errors.admin_name && <span className="field-error">{errors.admin_name}</span>}
        </label>
        <label>Admin password
          <input type="password" value={f.password} onChange={set("password")} autoComplete="new-password" aria-invalid={!!errors.password} />
          {errors.password && <span className="field-error">{errors.password}</span>}
        </label>
        <label>Confirm password
          <input type="password" value={f.confirm} onChange={set("confirm")} autoComplete="new-password" aria-invalid={!!errors.confirm} />
          {errors.confirm && <span className="field-error">{errors.confirm}</span>}
        </label>
        {formErr && <p className="error">{formErr}</p>}
        <button className="primary" type="submit" disabled={busy}>{busy ? "Creating…" : "Create organization"}</button>
        <p className="small muted center">Already have an account? <a href="#/login">Sign in</a></p>
      </form>
    </div>
  );
}
