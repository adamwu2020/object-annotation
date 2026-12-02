export type Role = "admin" | "manager" | "annotator" | "reviewer";
export interface Organization { id: string; name: string; email: string }
export interface User { id: string; username: string; role: Role; active: boolean; email?: string; org?: Organization }

export interface Category {
  id: number; name: string; supercategory: string; color: string; hotkey: number | null;
  aliases: string[]; prompt: string; thresholds: Record<string, number>; export_id: number;
}

export interface ProjectSettings {
  detector: string; low_threshold: number; bands: { high: number; medium: number };
  auto_accept: { enabled: boolean; qa_sample_rate: number }; min_box_size: number;
  duplicate_iou: number; rider_heuristic: boolean; queue_mode: "pool" | "assigned_only"; attributes: Record<string, string[] | "bool">;
}

export interface Project {
  id: string; name: string; description: string; settings: ProjectSettings;
  categories: Category[]; status_counts: Record<string, number>; created_at: string;
  assigned_to_me?: number;
}

export type Band = "high" | "medium" | "low" | "human";
export type AnnStatus = "proposed" | "accepted" | "rejected";

export interface Annotation {
  id: string; category_id: number; category?: string | null;
  bbox: [number, number, number, number];
  confidence: number | null; band: Band; source: "model" | "human" | "model_edited";
  status: AnnStatus; attributes: Record<string, string | boolean>; edited?: boolean;
  /** Consensus labeling: how many annotators drew this box, and the classes they chose. */
  consensus?: { votes: number; of: number; classes: Record<string, number>; agreed: boolean } | null;
  /** Other classes the model considered for the same box, e.g. truck for a car. */
  alternatives?: { category_id: number; category: string; confidence: number }[];
}

export interface Issue { level: "error" | "warning"; code: string; annotation_id?: string; other_id?: string; message?: string }

export interface ImageTask {
  id: string; project_id: string; file_name: string; width: number; height: number; status: string;
  version: number; url: string; thumb_url: string | null; uncertainty: number; model_version: string;
  meta: Record<string, unknown>; assignee: string | null; assigned_to: string | null; reviewed_by: string | null; qa_pending: boolean;
  qa_comment: string; flag_reason: string; flag_note: string; near_duplicate_of: string | null;
  annotations: Annotation[]; issues: Issue[];
  /** Set when this is the current user's private copy during consensus labeling. */
  task?: { id: string; status: "todo" | "in_progress" | "submitted" } | null;
  consensus?: { annotators: number; submitted: number; agreement: number | null; users: (string | null)[] | null } | null;
}

export interface Job {
  id: string; type: string; status: "queued" | "running" | "done" | "failed"; progress: number;
  result: Record<string, unknown>; error: string; created_at: string; finished_at: string | null;
}

export interface DatasetVersion {
  id: string; name: string; format: string; created_at: string; download_url: string;
  stats: { images: number; boxes: number; per_class: Record<string, number>; per_split: Record<string, number> };
  options: Record<string, unknown>;
}

export interface ImageRow {
  id: string; file_name: string; status: string; width: number; height: number; uncertainty: number;
  thumb_url: string | null; reviewed_by: string | null; assignee: string | null; assigned_to: string | null; flag_reason: string;
  qa_pending: boolean; near_duplicate_of: string | null; agreement: number | null;
}

export interface AssignmentRow {
  user: string; role: Role; remaining: number; done: number; assigned_total: number; last_assigned_at: string | null;
  consensus_todo: number; consensus_done: number; consensus_agreement: number | null;
}
export interface Assignments { unassigned: number; users: AssignmentRow[]; queue_mode: "pool" | "assigned_only" }
