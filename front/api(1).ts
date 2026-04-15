import type {
  FeedbackSubmitResponse,
  TaskDetailResponse,
  ScoreResponse,
  Scores,
  TaskCreateResponse
} from "./types";

// 生产环境可改为后端完整域名；本地开发默认同源代理。
const API_BASE = import.meta.env.VITE_API_BASE ?? "";

// 创建任务请求：当前是单专家流程，但字段保留便于后续扩展。
interface CreateTaskPayload {
  expert_id: string;
  source_type: "upload" | "record";
  filename: string;
  voice_part: "sopran" | "mezzo" | "tenor" | "baritone";

}

// 人工纠偏提交请求：原始分、修正分和 delta 同时上传，方便后端校验与追溯。
interface SubmitFeedbackPayload {
  expert_id: string;
  input_mode: "buttons" | "swipe";
  original_scores: Scores;
  corrected_scores: Scores;
  delta: Scores;
  comment?: string;
  client_ts: string;
}

// 统一处理 HTTP 错误与 JSON 解析，避免每个接口重复写样板逻辑。
async function handleJsonResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const rawText = await res.text();
    let message = rawText.trim();
    if (message !== "") {
      try {
        const parsed = JSON.parse(message) as { detail?: string; message?: string; error?: string };
        message = parsed.detail ?? parsed.message ?? parsed.error ?? message;
      } catch {
        // 保留后端返回的原始文本，便于排查代理或网关错误。
      }
    }
    throw new Error(message || `请求失败: ${res.status}`);
  }
  return (await res.json()) as T;
}

// 第一步：创建任务，拿到 task_id 与上传地址。
export async function createTask(payload: CreateTaskPayload): Promise<TaskCreateResponse> {
  const res = await fetch(`${API_BASE}/api/v1/tasks`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  return handleJsonResponse<TaskCreateResponse>(res);
}

// 第二步：上传音频文件。
export async function uploadTaskAudio(taskId: string, file: File): Promise<TaskCreateResponse> {
  const formData = new FormData();
  formData.append("file", file);
  const res = await fetch(`${API_BASE}/api/v1/tasks/${taskId}/audio`, {
    method: "PUT",
    body: formData
  });
  return handleJsonResponse<TaskCreateResponse>(res);
}

// 查询任务详情：用于恢复当前任务状态、补充“评分尚未完成”场景的状态同步。
export async function getTaskDetail(taskId: string): Promise<TaskDetailResponse> {
  const res = await fetch(`${API_BASE}/api/v1/tasks/${taskId}`, {
    method: "GET"
  });
  return handleJsonResponse<TaskDetailResponse>(res);
}

// 第三步：拉取 m1 评分结果。
export async function getTaskScore(taskId: string): Promise<ScoreResponse> {
  const res = await fetch(`${API_BASE}/api/v1/tasks/${taskId}/scores`, {
    method: "GET"
  });
  return handleJsonResponse<ScoreResponse>(res);
}

// 第四步：提交专家纠偏，用于后续 m2 训练。
export async function submitFeedback(
  taskId: string,
  payload: SubmitFeedbackPayload
): Promise<FeedbackSubmitResponse> {
  const res = await fetch(`${API_BASE}/api/v1/tasks/${taskId}/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  return handleJsonResponse<FeedbackSubmitResponse>(res);
}
