import Konva from "konva";
import { forwardRef, useEffect, useImperativeHandle, useMemo, useRef, useState } from "react";
import { Group, Image as KImage, Label, Layer, Line, Rect, Stage, Tag, Text, Transformer } from "react-konva";
import { isVisible, needsReview, useEditor } from "../editorStore";
import type { Annotation, Category } from "../types";
import { textOn } from "./color";

export interface CanvasHandle {
  fit: () => void;
  zoomToSelected: () => void;
}

interface Props { categories: Map<number, Category> }

const MIN_BOX = 3;

function clampBox(x: number, y: number, w: number, h: number, iw: number, ih: number): [number, number, number, number] {
  if (w < 0) { x += w; w = -w; }
  if (h < 0) { y += h; h = -h; }
  const x1 = Math.max(0, Math.min(x, iw)), y1 = Math.max(0, Math.min(y, ih));
  const x2 = Math.max(0, Math.min(x + w, iw)), y2 = Math.max(0, Math.min(y + h, ih));
  const r = (v: number) => Math.round(v * 100) / 100;
  return [r(x1), r(y1), r(x2 - x1), r(y2 - y1)];
}

function useHtmlImage(url: string | undefined) {
  const [img, setImg] = useState<HTMLImageElement | null>(null);
  useEffect(() => {
    if (!url) return;
    let alive = true;
    const el = new window.Image();
    el.onload = () => alive && setImg(el);
    el.src = url;
    return () => { alive = false; };
  }, [url]);
  return img;
}

export const AnnotationCanvas = forwardRef<CanvasHandle, Props>(function AnnotationCanvas({ categories }, ref) {
  const image = useEditor(s => s.image);
  const anns = useEditor(s => s.anns);
  const selectedId = useEditor(s => s.selectedId);
  const showLow = useEditor(s => s.showLow);
  const hideAll = useEditor(s => s.hideAll);
  const drawMode = useEditor(s => s.drawMode);
  const drawCategoryId = useEditor(s => s.drawCategoryId);
  const { select, updateBox, addBox, acceptBox } = useEditor.getState();

  const wrapRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<Konva.Stage>(null);
  const trRef = useRef<Konva.Transformer>(null);
  const [size, setSize] = useState({ w: 800, h: 600 });
  const [view, setView] = useState({ scale: 1, x: 0, y: 0 });
  const [draft, setDraft] = useState<{ x: number; y: number; w: number; h: number } | null>(null);
  const [pointer, setPointer] = useState<{ x: number; y: number } | null>(null);
  const htmlImg = useHtmlImage(image?.url);
  const iw = image?.width ?? 1, ih = image?.height ?? 1;

  // Track container size.
  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setSize({ w: e.contentRect.width, h: e.contentRect.height }));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const fit = () => {
    const s = Math.min(size.w / iw, size.h / ih) * 0.98;
    setView({ scale: s, x: (size.w - iw * s) / 2, y: (size.h - ih * s) / 2 });
  };
  const zoomTo = (b: [number, number, number, number]) => {
    const [x, y, w, h] = b;
    const s = Math.min(8, Math.min(size.w / (w * 3), size.h / (h * 3)));
    setView({ scale: s, x: size.w / 2 - (x + w / 2) * s, y: size.h / 2 - (y + h / 2) * s });
  };
  useImperativeHandle(ref, () => ({
    fit,
    zoomToSelected: () => {
      const a = useEditor.getState().anns.find(x => x.id === useEditor.getState().selectedId);
      if (a) zoomTo(a.bbox); else fit();
    },
  }));
  // Fit when a new image arrives or the viewport resizes.
  useEffect(fit, [image?.id, size.w, size.h]); // eslint-disable-line react-hooks/exhaustive-deps

  const visible = useMemo(() => (hideAll ? [] : anns.filter(a => isVisible(a, showLow))), [anns, showLow, hideAll]);

  // Attach transformer to the selected box.
  useEffect(() => {
    const tr = trRef.current, stage = stageRef.current;
    if (!tr || !stage) return;
    const node = selectedId && !drawMode ? stage.findOne(`#box-${selectedId}`) : null;
    tr.nodes(node ? [node] : []);
    tr.getLayer()?.batchDraw();
  }, [selectedId, visible, drawMode]);

  const imgPoint = () => {
    const p = stageRef.current?.getRelativePointerPosition();
    return p ? { x: p.x, y: p.y } : null;
  };

  const onWheel = (e: Konva.KonvaEventObject<WheelEvent>) => {
    e.evt.preventDefault();
    const stage = stageRef.current!;
    const p = stage.getPointerPosition()!;
    const factor = e.evt.deltaY > 0 ? 1 / 1.12 : 1.12;
    const s = Math.max(0.05, Math.min(40, view.scale * factor));
    const ix = (p.x - view.x) / view.scale, iy = (p.y - view.y) / view.scale;
    setView({ scale: s, x: p.x - ix * s, y: p.y - iy * s });
  };

  const onMouseDown = (e: Konva.KonvaEventObject<MouseEvent>) => {
    if (drawMode) {
      const p = imgPoint();
      if (p) setDraft({ x: p.x, y: p.y, w: 0, h: 0 });
      return;
    }
    if (e.target === stageRef.current || e.target.name() === "bg") select(null);
  };
  const onMouseMove = () => {
    const p = imgPoint();
    if (drawMode) setPointer(p);
    if (draft && p) setDraft({ ...draft, w: p.x - draft.x, h: p.y - draft.y });
  };
  const onMouseUp = () => {
    if (!draft) return;
    const [x, y, w, h] = clampBox(draft.x, draft.y, draft.w, draft.h, iw, ih);
    setDraft(null);
    if (w >= MIN_BOX && h >= MIN_BOX && drawCategoryId != null) addBox([x, y, w, h], drawCategoryId);
  };

  const k = 1 / view.scale; // keep labels/handles a constant screen size

  return (
    <div ref={wrapRef} className={`canvas-wrap${drawMode ? " drawing" : ""}`}>
      <Stage
        ref={stageRef}
        width={size.w}
        height={size.h}
        scaleX={view.scale}
        scaleY={view.scale}
        x={view.x}
        y={view.y}
        draggable={!drawMode}
        onDragEnd={e => { if (e.target === stageRef.current) setView(v => ({ ...v, x: e.target.x(), y: e.target.y() })); }}
        onWheel={onWheel}
        onMouseDown={onMouseDown}
        onMouseMove={onMouseMove}
        onMouseUp={onMouseUp}
        onMouseLeave={() => setPointer(null)}
      >
        <Layer>
          {htmlImg && <KImage image={htmlImg} width={iw} height={ih} name="bg" />}
        </Layer>
        <Layer>
          {visible.map(a => (
            <Box
              key={a.id}
              a={a}
              cat={categories.get(a.category_id)}
              selected={a.id === selectedId}
              k={k}
              interactive={!drawMode}
              onSelect={() => {
                if (a.band === "low" && a.status === "proposed") acceptBox(a.id); // promote suggestion
                select(a.id);
              }}
              onChange={bbox => updateBox(a.id, { bbox: clampBox(...bbox, iw, ih) })}
            />
          ))}
          {draft && (
            <Rect x={draft.x} y={draft.y} width={draft.w} height={draft.h}
              stroke={categories.get(drawCategoryId ?? -1)?.color ?? "#fff"} strokeWidth={2} strokeScaleEnabled={false}
              dash={[6, 4]} listening={false} />
          )}
          {drawMode && pointer && !draft && (
            <>
              <Line points={[pointer.x, 0, pointer.x, ih]} stroke="#fff" opacity={0.6} strokeWidth={1} strokeScaleEnabled={false} dash={[4, 4]} listening={false} />
              <Line points={[0, pointer.y, iw, pointer.y]} stroke="#fff" opacity={0.6} strokeWidth={1} strokeScaleEnabled={false} dash={[4, 4]} listening={false} />
            </>
          )}
          <Transformer
            ref={trRef}
            rotateEnabled={false}
            keepRatio={false}
            ignoreStroke
            anchorSize={8}
            borderEnabled={false}
            anchorStroke="#fff"
            anchorFill="#111"
            boundBoxFunc={(oldB, newB) => (newB.width < MIN_BOX || newB.height < MIN_BOX ? oldB : newB)}
          />
        </Layer>
      </Stage>
    </div>
  );
});

interface BoxProps {
  a: Annotation; cat?: Category; selected: boolean; k: number; interactive: boolean;
  onSelect: () => void; onChange: (b: [number, number, number, number]) => void;
}

function Box({ a, cat, selected, k, interactive, onSelect, onChange }: BoxProps) {
  const [x, y, w, h] = a.bbox;
  const color = cat?.color ?? "#999";
  const ghost = a.band === "low" && a.status === "proposed";
  const pending = needsReview(a);
  const dash = ghost ? [2, 4] : pending ? [8, 5] : undefined;
  // Consensus boxes show votes ("2/3") instead of model confidence.
  const conf = a.consensus ? ` ${a.consensus.votes}/${a.consensus.of}` : a.confidence != null ? ` ${a.confidence.toFixed(2)}` : "";
  const label = `${cat?.name ?? "?"}${conf}${a.edited || a.source === "model_edited" ? " ✎" : ""}`;

  return (
    <Group opacity={ghost ? 0.75 : 1}>
      <Rect
        id={`box-${a.id}`}
        x={x} y={y} width={w} height={h}
        stroke={color}
        strokeWidth={selected ? 3 : 2}
        strokeScaleEnabled={false}
        dash={dash}
        fill={selected ? `${color}22` : pending ? `${color}14` : undefined}
        shadowColor="#000" shadowBlur={selected ? 0 : 2} shadowOpacity={0.6} shadowForStrokeEnabled
        draggable={interactive && selected}
        listening={interactive}
        onMouseDown={e => { e.cancelBubble = true; onSelect(); }}
        onDragEnd={e => { e.cancelBubble = true; onChange([e.target.x(), e.target.y(), w, h]); }}
        onTransformEnd={e => {
          const n = e.target;
          const nw = n.width() * n.scaleX(), nh = n.height() * n.scaleY();
          n.scaleX(1); n.scaleY(1);
          onChange([n.x(), n.y(), nw, nh]);
        }}
      />
      <Label x={x} y={y} offsetY={18 * k} listening={false}>
        <Tag fill={color} opacity={ghost ? 0.6 : 0.9} cornerRadius={2 * k} />
        <Text text={label} fontSize={12 * k} padding={3 * k} fill={textOn(color)} fontStyle="600"
          fontFamily="ui-sans-serif, system-ui, sans-serif" />
      </Label>
    </Group>
  );
}
