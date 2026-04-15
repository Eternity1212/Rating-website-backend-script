// 评分维度固定为 10 项，前后端都依赖这一组 key 做数据对齐。
export const SKILLS = [
  "vibrato",
  "throat",
  "position",
  "open",
  "clean",
  "resonate",
  "unify",
  "falsetto",
  "chest",
  "nasal"
] as const;

export type SkillName = (typeof SKILLS)[number];
// 每个技巧分值都用 number 表示，前端展示与后端传输统一使用这个结构。
export type Scores = Record<SkillName, number>;

// 任务状态机：从创建、上传、推理、反馈到训练完成/失败。
export type TaskStatus =
  | "CREATED"
  | "UPLOADED"
  | "INFER_QUEUED"
  | "INFER_RUNNING"
  | "SCORED"
  | "FEEDBACK_GIVEN"
  | "TRAIN_QUEUED"
  | "TRAINED"
  | "INFER_FAILED"
  | "TRAIN_FAILED";

// 创建任务后返回任务 id 和音频上传地址。
export interface TaskCreateResponse {
  task_id: string;
  upload_url: string;
  status: TaskStatus;
}

export interface InferenceResultResponse {
  task_id: string;
  host_id: string;
  model_version: string;
  scores: Scores;
  latency_ms: number;
  trace_id: string;
  created_at: string;
}

export interface FeedbackResponse {
  feedback_id: string;
  task_id: string;
  expert_id: string;
  input_mode: "buttons" | "swipe";
  original_scores: Scores;
  corrected_scores: Scores;
  delta: Scores;
  comment: string | null;
  client_ts: string;
  created_at: string;
  acked_for_training: boolean;
}

export interface TaskDetailResponse {
  task_id: string;
  expert_id: string;
  source_type: "upload" | "record";
  filename: string;
  status: TaskStatus;
  audio_url: string | null;
  created_at: string;
  updated_at: string;
  m1_result: InferenceResultResponse | null;
  feedback: FeedbackResponse | null;
}

// 查询 m1 评分结果时返回的结构。
export interface ScoreResponse {
  task_id: string;
  model_version: string;
  scores: Scores;
  status: TaskStatus;
}

// 提交人工纠偏后返回的确认结果。
export interface FeedbackSubmitResponse {
  task_id: string;
  status: TaskStatus;
  feedback_id: string;
}
