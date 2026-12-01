import { create } from "zustand";

interface Toast { id: number; kind: "info" | "error"; text: string }
interface ToastState { toasts: Toast[]; push: (kind: Toast["kind"], text: string) => void; dismiss: (id: number) => void }

let seq = 0;
const useToastStore = create<ToastState>((set, get) => ({
  toasts: [],
  push: (kind, text) => {
    const id = ++seq;
    set({ toasts: [...get().toasts.slice(-3), { id, kind, text }] });
    setTimeout(() => get().dismiss(id), kind === "error" ? 6000 : 3500);
  },
  dismiss: id => set({ toasts: get().toasts.filter(t => t.id !== id) }),
}));

export function useToasts() {
  const push = useToastStore(s => s.push);
  return { info: (t: string) => push("info", t), error: (t: string) => push("error", t) };
}

export function Toasts() {
  const { toasts, dismiss } = useToastStore();
  return (
    <div className="toasts" role="status" aria-live="polite">
      {toasts.map(t => <div key={t.id} className={`toast ${t.kind}`} onClick={() => dismiss(t.id)}>{t.text}</div>)}
    </div>
  );
}
