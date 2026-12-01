import { create } from "zustand";
import type { Annotation, Category, ImageTask } from "./types";

type BBox = [number, number, number, number];

export const newId = () =>
  (crypto.randomUUID?.() ?? `${Date.now()}${Math.random()}`).replace(/[^a-f0-9]/gi, "").slice(0, 32).padEnd(32, "0");

/** Is the box drawn on the canvas right now? */
export function isVisible(a: Annotation, showLow: boolean): boolean {
  if (a.status === "rejected") return false;
  if (a.band === "low" && a.status === "proposed") return showLow;
  return true;
}

/** Needs an explicit human decision before submit (medium band or un-promoted human box). */
export const needsReview = (a: Annotation) => a.status === "proposed" && a.band !== "low";

interface EditorState {
  image: ImageTask | null;
  anns: Annotation[];
  selectedId: string | null;
  showLow: boolean;
  hideAll: boolean;
  drawMode: boolean;
  drawCategoryId: number | null;
  past: Annotation[][];
  future: Annotation[][];
  /** Bumped on every local edit; the autosaver compares it with the last saved revision. */
  revision: number;

  load: (img: ImageTask, categories: Category[]) => void;
  setVersion: (v: number) => void;
  select: (id: string | null) => void;
  toggleLow: () => void;
  setHideAll: (v: boolean) => void;
  setDrawMode: (v: boolean) => void;
  setDrawCategory: (id: number) => void;

  addBox: (bbox: BBox, categoryId: number) => void;
  updateBox: (id: string, patch: Partial<Pick<Annotation, "bbox" | "category_id" | "attributes" | "status">>, opts?: { coalesce?: boolean }) => void;
  deleteBox: (id: string) => void;
  acceptBox: (id: string) => void;
  acceptAll: () => void;
  undo: () => void;
  redo: () => void;
}

const HISTORY_LIMIT = 200;

export const useEditor = create<EditorState>((set, get) => {
  /** Apply a mutation and record undo history. */
  const commit = (next: Annotation[], extra: Partial<EditorState> = {}, coalesce = false) => {
    const { anns, past } = get();
    set({
      anns: next,
      past: coalesce ? past : [...past.slice(-HISTORY_LIMIT), anns],
      future: [],
      revision: get().revision + 1,
      ...extra,
    });
  };

  return {
    image: null, anns: [], selectedId: null, showLow: false, hideAll: false, drawMode: false,
    drawCategoryId: null, past: [], future: [], revision: 0,

    load: (img, categories) => {
      const prev = get().drawCategoryId;
      set({
        image: img, anns: img.annotations, selectedId: null, past: [], future: [], revision: 0,
        drawMode: false, hideAll: false,
        drawCategoryId: prev && categories.some(c => c.id === prev) ? prev : categories[0]?.id ?? null,
      });
    },
    setVersion: v => { const img = get().image; if (img) set({ image: { ...img, version: v } }); },
    select: id => set({ selectedId: id }),
    toggleLow: () => set({ showLow: !get().showLow }),
    setHideAll: v => set({ hideAll: v }),
    setDrawMode: v => set({ drawMode: v, selectedId: v ? null : get().selectedId }),
    setDrawCategory: id => set({ drawCategoryId: id }),

    addBox: (bbox, categoryId) => {
      const a: Annotation = {
        id: newId(), category_id: categoryId, bbox, confidence: null, band: "human", source: "human",
        status: "accepted", attributes: {},
      };
      commit([...get().anns, a], { selectedId: a.id, drawMode: false, drawCategoryId: categoryId });
    },

    updateBox: (id, patch, opts) => {
      const next = get().anns.map(a => {
        if (a.id !== id) return a;
        const u = { ...a, ...patch };
        // Touching geometry or class of a proposed box counts as confirming it.
        if ((patch.bbox || patch.category_id !== undefined) && u.status === "proposed") u.status = "accepted";
        if (u.source === "model" && (patch.bbox || patch.category_id !== undefined)) u.edited = true;
        return u;
      });
      commit(next, patch.category_id !== undefined ? { drawCategoryId: patch.category_id } : {}, opts?.coalesce);
    },

    deleteBox: id => {
      const { anns, showLow } = get();
      const target = anns.find(a => a.id === id);
      if (!target) return;
      // Model boxes are kept as "rejected" so precision can be measured; human boxes are removed.
      const next = target.source === "human"
        ? anns.filter(a => a.id !== id)
        : anns.map(a => (a.id === id ? { ...a, status: "rejected" as const } : a));
      const visible = next.filter(a => isVisible(a, showLow));
      const idx = anns.filter(a => isVisible(a, showLow)).findIndex(a => a.id === id);
      commit(next, { selectedId: visible[Math.min(idx, visible.length - 1)]?.id ?? null });
    },

    acceptBox: id => {
      const { anns, showLow } = get();
      const next = anns.map(a => (a.id === id ? { ...a, status: "accepted" as const } : a));
      const pending = next.filter(a => isVisible(a, showLow) && needsReview(a));
      commit(next, { selectedId: pending[0]?.id ?? id });
    },

    acceptAll: () => {
      const { anns, showLow } = get();
      commit(anns.map(a => (isVisible(a, showLow) && a.status === "proposed" ? { ...a, status: "accepted" as const } : a)));
    },

    undo: () => {
      const { past, anns, future } = get();
      if (!past.length) return;
      set({ anns: past[past.length - 1], past: past.slice(0, -1), future: [anns, ...future], revision: get().revision + 1 });
    },
    redo: () => {
      const { past, anns, future } = get();
      if (!future.length) return;
      set({ anns: future[0], future: future.slice(1), past: [...past, anns], revision: get().revision + 1 });
    },
  };
});
