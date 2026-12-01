import { useEffect, useRef } from "react";

const COMMON: [string, string][] = [
  ["Tab / Shift+Tab", "Next / previous box (boxes needing review first)"],
  ["A", "Confirm the selected box"],
  ["1 – 9", "Set class of selected box (or class for the next new box)"],
  ["C", "Class picker with type-ahead"],
  ["B, then drag", "Draw a new box"],
  ["D / Backspace", "Delete selected box"],
  ["Arrows", "Nudge box 1px (Shift = 10px)"],
  ["Alt + Arrows", "Resize box from the right/bottom edge"],
  ["H", "Show / hide low-confidence suggestions (click one to keep it)"],
  ["Hold `", "Hide all boxes to see the raw image"],
  ["Z / 0", "Zoom to selected box / fit image"],
  ["Scroll / drag", "Zoom / pan"],
  ["⌘Z / ⌘⇧Z", "Undo / redo"],
  ["S", "Skip image (returns it to the queue)"],
  ["Esc", "Cancel drawing / deselect"],
];

export function HelpOverlay({ mode, onClose }: { mode: "review" | "qa"; onClose: () => void }) {
  const ref = useRef<HTMLDivElement>(null);
  // Focus the dialog without scrolling it (autofocusing the bottom button would scroll the content).
  useEffect(() => { ref.current?.focus({ preventScroll: true }); }, []);
  const first: [string, string][] = mode === "qa"
    ? [["Space / Enter", "Approve & load next"], ["R", "Reject with a comment"]]
    : [["Space / Enter", "Accept all visible boxes, submit & load next"], ["F", "Flag image (ambiguous, privacy, …)"]];
  return (
    <div className="modal-backdrop" onMouseDown={onClose} onKeyDown={e => e.key === "Escape" && onClose()}>
      <div className="modal help" ref={ref} tabIndex={-1} role="dialog" aria-label="Keyboard shortcuts" onMouseDown={e => e.stopPropagation()}>
        <h3>Keyboard shortcuts</h3>
        <table><tbody>
          {[...first, ...COMMON].map(([k, v]) => <tr key={k}><td><kbd>{k}</kbd></td><td>{v}</td></tr>)}
        </tbody></table>
        <h3>Box styles</h3>
        <ul className="legend small">
          <li><span className="sample solid" /> Solid: accepted (high confidence or confirmed)</li>
          <li><span className="sample dashed" /> Dashed: medium confidence, needs a confirm</li>
          <li><span className="sample dotted" /> Dotted: low-confidence suggestion (H)</li>
          <li>✎ marks a model box a person edited</li>
        </ul>
        <h3>Guidelines</h3>
        <ul className="small">
          <li>Boxes are tight around the <b>visible</b> part of the object.</li>
          <li>Objects smaller than 10×10 px: delete or mark <i>difficult</i>.</li>
          <li>Reflections, posters and billboards are not labeled.</li>
          <li>Use <i>crowd</i> for a group that can't be separated.</li>
        </ul>
        <div className="row end"><button className="primary" onClick={onClose}>Got it</button></div>
      </div>
    </div>
  );
}
