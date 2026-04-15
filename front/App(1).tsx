import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type PointerEvent as ReactPointerEvent
} from "react";
import { createTask, getTaskDetail, getTaskScore, submitFeedback, uploadTaskAudio } from "./api";
import { SKILLS, type Scores, type SkillName, type TaskDetailResponse, type TaskStatus } from "./types";

type AppStep =
  | "upload"
  | "waiting-score"
  | "adjust-score"
  | "submitting-feedback"
  | "feedback-complete";

const EXPERT_ID = "expert_default";

const SKILL_META: Record<SkillName, { zh: string; en: string; color: string }> = {
  vibrato: { zh: "颤音", en: "Vibrato", color: "#ff7d7d" },
  throat: { zh: "喉头", en: "Throat", color: "#ffab5f" },
  position: { zh: "位置", en: "Position", color: "#ffd84c" },
  open: { zh: "打开", en: "Open", color: "#4ad67f" },
  clean: { zh: "干净", en: "Clean", color: "#36d2ff" },
  resonate: { zh: "共鸣", en: "Resonate", color: "#67b0ff" },
  unify: { zh: "统一", en: "Unify", color: "#af89ff" },
  falsetto: { zh: "假声", en: "Falsetto", color: "#ff95d6" },
  chest: { zh: "胸声", en: "Chest", color: "#8ad5ff" },
  nasal: { zh: "鼻音", en: "Nasal", color: "#b5a5ff" }
};

const STEP_LABEL: Record<AppStep, string> = {
  upload: "等待上传音频",
  "waiting-score": "音频已提交，等待主机评分",
  "adjust-score": "已获取评分，可人工纠偏",
  "submitting-feedback": "正在提交人工评分",
  "feedback-complete": "人工评分已保存"
};

const TASK_STATUS_LABEL: Record<TaskStatus, string> = {
  CREATED: "已创建，等待上传音频",
  UPLOADED: "音频已上传",
  INFER_QUEUED: "已进入评分队列",
  INFER_RUNNING: "主机评分中",
  SCORED: "评分已完成",
  FEEDBACK_GIVEN: "人工评分已保存",
  TRAIN_QUEUED: "训练队列中",
  TRAINED: "训练已完成",
  INFER_FAILED: "评分失败",
  TRAIN_FAILED: "训练失败"
};

const ACTIVE_TASK_STORAGE_KEY = "vocal-rl.active-task-id";
const VOICE_OPTIONS = ["SOPRANO", "MEZZO", "TENOR", "BARITONE"] as const;

const EMPTY_SWIPE_START: Record<SkillName, number | null> = Object.fromEntries(
  SKILLS.map((skill) => [skill, null])
) as Record<SkillName, number | null>;

const EMPTY_SWIPE_SCORE: Record<SkillName, number | null> = Object.fromEntries(
  SKILLS.map((skill) => [skill, null])
) as Record<SkillName, number | null>;

const EMPTY_SWIPE_STEPS: Record<SkillName, number> = Object.fromEntries(
  SKILLS.map((skill) => [skill, 0])
) as Record<SkillName, number>;

//新增

const UI_TO_API_VOICE_PART = {
  SOPRANO: "sopran",
  MEZZO: "mezzo",
  TENOR: "tenor",
  BARITONE: "baritone"
  } as const;




const SWIPE_STEP_PX = 36;
const MAX_SCORE = 5;
const MIN_SCORE = 1;
const MAX_SWIPE_OFFSET = SWIPE_STEP_PX * 2.5;

type MicrophoneOption = {
  deviceId: string;
  label: string;
};

// 单项质检结果：用于页面逐条展示“通过/未通过”。
type QaMetric = {
  key: string;
  label: string;
  value: string;
  passed: boolean;
};

// 整体质检报告：全部通过才允许录音任务提交。
type RecordingQaReport = {
  passed: boolean;
  metrics: QaMetric[];
};

// 录音计时显示（mm:ss）。
function formatDuration(ms: number): string {
  const totalSeconds = Math.max(0, Math.floor(ms / 1000));
  const minutes = Math.floor(totalSeconds / 60)
    .toString()
    .padStart(2, "0");
  const seconds = (totalSeconds % 60).toString().padStart(2, "0");
  return `${minutes}:${seconds}`;
}

// 将线性幅值换算为 dBFS，便于观察音量与峰值。
function formatDb(value: number): string {
  if (!Number.isFinite(value)) {
    return "-∞ dBFS";
  }
  return `${value.toFixed(1)} dBFS`;
}

// 录后音质检查：根据波形统计结果给出门禁判定。
function analyzeRecordingQuality(buffer: AudioBuffer): RecordingQaReport {
  const channelCount = Math.max(1, buffer.numberOfChannels);
  const totalSamples = buffer.length;
  const sampleRate = buffer.sampleRate;
  const mix = new Float32Array(totalSamples);
  for (let channel = 0; channel < channelCount; channel += 1) {
    const data = buffer.getChannelData(channel);
    for (let index = 0; index < totalSamples; index += 1) {
      mix[index] += data[index] / channelCount;
    }
  }

  let peak = 0;
  let sumSquares = 0;
  let silenceCount = 0;
  let clippingCount = 0;
  const silenceThreshold = 0.01;

  for (let index = 0; index < mix.length; index += 1) {
    const abs = Math.abs(mix[index]);
    if (abs > peak) {
      peak = abs;
    }
    sumSquares += mix[index] * mix[index];
    if (abs < silenceThreshold) {
      silenceCount += 1;
    }
    if (abs > 0.995) {
      clippingCount += 1;
    }
  }

  const rms = Math.sqrt(sumSquares / Math.max(1, mix.length));
  const rmsDb = 20 * Math.log10(rms + 1e-12);
  const peakDb = 20 * Math.log10(peak + 1e-12);
  const silenceRatio = silenceCount / Math.max(1, mix.length);
  const clippingRatio = clippingCount / Math.max(1, mix.length);
  const durationSec = buffer.duration;

  const noiseWindow = Math.min(mix.length, Math.floor(sampleRate * 0.4));
  let noisePower = 1e-12;
  if (noiseWindow > 0) {
    let noiseSum = 0;
    for (let index = 0; index < noiseWindow; index += 1) {
      noiseSum += mix[index] * mix[index];
    }
    for (let index = mix.length - noiseWindow; index < mix.length; index += 1) {
      noiseSum += mix[index] * mix[index];
    }
    noisePower = noiseSum / (noiseWindow * 2);
  }
  const signalPower = sumSquares / Math.max(1, mix.length);
  const speechPower = Math.max(signalPower - noisePower, 1e-12);
  const snrDb = 10 * Math.log10((speechPower + 1e-12) / (noisePower + 1e-12));

  const metrics: QaMetric[] = [
    {
      key: "duration",
      label: "时长",
      value: `${durationSec.toFixed(1)}s`,
      passed: durationSec >= 1.5 && durationSec <= 30
    },
    {
      key: "rms",
      label: "RMS",
      value: formatDb(rmsDb),
      passed: rmsDb >= -40 && rmsDb <= -8
    },
    {
      key: "peak",
      label: "峰值",
      value: formatDb(peakDb),
      passed: peakDb <= -0.3
    },
    {
      key: "silence",
      label: "静音比例",
      value: `${(silenceRatio * 100).toFixed(1)}%`,
      passed: silenceRatio <= 0.7
    },
    {
      key: "clipping",
      label: "削波率",
      value: `${(clippingRatio * 100).toFixed(3)}%`,
      passed: clippingRatio <= 0.5 / 100
    },
    {
      key: "snr",
      label: "SNR粗估",
      value: `${snrDb.toFixed(1)} dB`,
      passed: snrDb >= 8
    }
  ];

  return {
    passed: metrics.every((item) => item.passed),
    metrics
  };
}

// 选择浏览器支持的录音编码；后续统一转成 44100/24bit WAV。
function chooseRecordingMimeType(): string {
  const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4"];
  const selected = candidates.find((item) => MediaRecorder.isTypeSupported(item));
  return selected ?? "";
}

// 先把 MediaRecorder 产物解码成 AudioBuffer，方便重采样与质检。
async function decodeBlobToAudioBuffer(blob: Blob): Promise<AudioBuffer> {
  const context = new AudioContext();
  try {
    const arrayBuffer = await blob.arrayBuffer();
    const decoded = await context.decodeAudioData(arrayBuffer.slice(0));
    return decoded;
  } finally {
    await context.close();
  }
}

// 统一重采样到 44100Hz，避免不同设备采样率不一致。
async function resampleAudioBuffer(input: AudioBuffer, targetSampleRate: number): Promise<AudioBuffer> {
  if (input.sampleRate === targetSampleRate) {
    return input;
  }
  const frameCount = Math.ceil(input.duration * targetSampleRate);
  const offline = new OfflineAudioContext(input.numberOfChannels, frameCount, targetSampleRate);
  const source = offline.createBufferSource();
  source.buffer = input;
  source.connect(offline.destination);
  source.start(0);
  return offline.startRendering();
}

// 导出 24bit PCM WAV，满足你的采样格式要求。
function encodeWav24(audioBuffer: AudioBuffer): Blob {
  const numChannels = Math.min(audioBuffer.numberOfChannels, 2);
  const sampleRate = audioBuffer.sampleRate;
  const samplesPerChannel = audioBuffer.length;
  const bytesPerSample = 3;
  const blockAlign = numChannels * bytesPerSample;
  const byteRate = sampleRate * blockAlign;
  const dataSize = samplesPerChannel * blockAlign;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  function writeString(offset: number, value: string): void {
    for (let index = 0; index < value.length; index += 1) {
      view.setUint8(offset + index, value.charCodeAt(index));
    }
  }

  writeString(0, "RIFF");
  view.setUint32(4, 36 + dataSize, true);
  writeString(8, "WAVE");
  writeString(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, 24, true);
  writeString(36, "data");
  view.setUint32(40, dataSize, true);

  const channelData = Array.from({ length: numChannels }, (_, index) => audioBuffer.getChannelData(index));
  let offset = 44;
  for (let frame = 0; frame < samplesPerChannel; frame += 1) {
    for (let channel = 0; channel < numChannels; channel += 1) {
      const sample = Math.max(-1, Math.min(1, channelData[channel][frame]));
      let pcm = sample < 0 ? Math.round(sample * 0x800000) : Math.round(sample * 0x7fffff);
      if (pcm < 0) {
        pcm += 0x1000000;
      }
      view.setUint8(offset, pcm & 0xff);
      view.setUint8(offset + 1, (pcm >> 8) & 0xff);
      view.setUint8(offset + 2, (pcm >> 16) & 0xff);
      offset += 3;
    }
  }
  return new Blob([buffer], { type: "audio/wav" });
}

function formatTaskSubmitTime(value: Date): string {
  const year = value.getFullYear().toString();
  const month = (value.getMonth() + 1).toString().padStart(2, "0");
  const day = value.getDate().toString().padStart(2, "0");
  const hour = value.getHours().toString().padStart(2, "0");
  const minute = value.getMinutes().toString().padStart(2, "0");
  const second = value.getSeconds().toString().padStart(2, "0");
  return `${year}${month}${day}-${hour}${minute}${second}`;
}

function normalizeTaskLabel(value: string): string {
  const withoutExt = value.replace(/\.[^./\\]+$/, "");
  const normalized = withoutExt
    .trim()
    .replace(/\s+/g, "-")
    .replace(/[^\w\u4e00-\u9fa5-]+/g, "-")
    .replace(/-+/g, "-")
    .replace(/^-+|-+$/g, "");
  return normalized === "" ? "task" : normalized.slice(0, 48);
}

function buildTaskName(submitTime: Date, rawLabel: string): string {
  return `${formatTaskSubmitTime(submitTime)}-${normalizeTaskLabel(rawLabel)}`;
}

function clampScore(value: number): number {
  return Math.max(MIN_SCORE, Math.min(MAX_SCORE, value));
}

function persistActiveTaskId(nextTaskId: string): void {
  if (typeof window === "undefined") {
    return;
  }
  if (nextTaskId.trim() === "") {
    window.sessionStorage.removeItem(ACTIVE_TASK_STORAGE_KEY);
    return;
  }
  window.sessionStorage.setItem(ACTIVE_TASK_STORAGE_KEY, nextTaskId);
}

function readPersistedTaskId(): string {
  if (typeof window === "undefined") {
    return "";
  }
  return window.sessionStorage.getItem(ACTIVE_TASK_STORAGE_KEY) ?? "";
}

export default function App(): JSX.Element {
  // 业务状态：任务、评分、页面流程。
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [taskId, setTaskId] = useState<string>("");
  const [modelVersion, setModelVersion] = useState<string>("");
  const [originalScores, setOriginalScores] = useState<Scores | null>(null);
  const [correctedScores, setCorrectedScores] = useState<Scores | null>(null);
  const [step, setStep] = useState<AppStep>("upload");
  const [sourceType, setSourceType] = useState<"upload" | "record">("upload");
  const [voiceType, setVoiceType] = useState<"SOPRANO" | "MEZZO" | "TENOR" | "BARITONE">("SOPRANO");
  const [comment, setComment] = useState<string>("");
  const [isRecording, setIsRecording] = useState<boolean>(false);
  const [recordPreviewUrl, setRecordPreviewUrl] = useState<string>("");
  const [microphones, setMicrophones] = useState<MicrophoneOption[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>("");
  const [recordDurationMs, setRecordDurationMs] = useState<number>(0);
  const [liveRmsDb, setLiveRmsDb] = useState<number>(Number.NEGATIVE_INFINITY);
  const [livePeakDb, setLivePeakDb] = useState<number>(Number.NEGATIVE_INFINITY);
  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false);
  const [isUploading, setIsUploading] = useState<boolean>(false);
  const [isFetchingScore, setIsFetchingScore] = useState<boolean>(false);
  const [isSubmittingFeedback, setIsSubmittingFeedback] = useState<boolean>(false);
  const [isRestoringTask, setIsRestoringTask] = useState<boolean>(true);
  const [qaReport, setQaReport] = useState<RecordingQaReport | null>(null);
  const [recordTaskName, setRecordTaskName] = useState<string>("");
  const [activeSwipeSkill, setActiveSwipeSkill] = useState<SkillName | null>(null);
  const [activeSwipeOffset, setActiveSwipeOffset] = useState<number>(0);
  const [errorMessage, setErrorMessage] = useState<string>("");
  const [successMessage, setSuccessMessage] = useState<string>("");
  const [inputMode, setInputMode] = useState<"buttons" | "swipe">("buttons");
  // 录音与监看资源句柄（MediaRecorder + AudioContext + canvas 渲染循环）。
  const recorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<BlobPart[]>([]);
  const recordStartAtRef = useRef<number>(0);
  const monitorContextRef = useRef<AudioContext | null>(null);
  const monitorAnalyserRef = useRef<AnalyserNode | null>(null);
  const monitorSourceRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const monitorRafRef = useRef<number | null>(null);
  const waveCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const swipeStartXRef = useRef<Record<SkillName, number | null>>({ ...EMPTY_SWIPE_START });
  const swipeStartScoreRef = useRef<Record<SkillName, number | null>>({ ...EMPTY_SWIPE_SCORE });
  const swipeAppliedStepsRef = useRef<Record<SkillName, number>>({ ...EMPTY_SWIPE_STEPS });

  const canSubmitUpload =
    selectedFile !== null &&
    taskId === "" &&
    !isUploading &&
    !isRestoringTask &&
    !isAnalyzing &&
    (sourceType !== "record" || (qaReport !== null && qaReport.passed && recordTaskName.trim() !== ""));
  const canSubmitFeedback = correctedScores !== null && taskId !== "" && !isSubmittingFeedback;

  const deltaScores = useMemo((): Scores | null => {
    if (!originalScores || !correctedScores) {
      return null;
    }
    return {
      vibrato: correctedScores.vibrato - originalScores.vibrato,
      throat: correctedScores.throat - originalScores.throat,
      position: correctedScores.position - originalScores.position,
      open: correctedScores.open - originalScores.open,
      clean: correctedScores.clean - originalScores.clean,
      resonate: correctedScores.resonate - originalScores.resonate,
      unify: correctedScores.unify - originalScores.unify,
      falsetto: correctedScores.falsetto - originalScores.falsetto,
      chest: correctedScores.chest - originalScores.chest,
      nasal: correctedScores.nasal - originalScores.nasal
    };
  }, [correctedScores, originalScores]);

  const orderedSkills = useMemo(() => [...SKILLS], []);
  const selectedDeviceLabel = useMemo(() => {
    const target = microphones.find((item) => item.deviceId === selectedDeviceId);
    return target?.label ?? "未选择麦克风";
  }, [microphones, selectedDeviceId]);

  function resetSwipeState(): void {
    swipeStartXRef.current = { ...EMPTY_SWIPE_START };
    swipeStartScoreRef.current = { ...EMPTY_SWIPE_SCORE };
    swipeAppliedStepsRef.current = { ...EMPTY_SWIPE_STEPS };
    setActiveSwipeSkill(null);
    setActiveSwipeOffset(0);
  }

  function clearScoringState(): void {
    setTaskId("");
    setModelVersion("");
    setOriginalScores(null);
    setCorrectedScores(null);
    setStep("upload");
    setComment("");
    setInputMode("buttons");
    persistActiveTaskId("");
    resetSwipeState();
  }

  function applyTaskDetail(detail: TaskDetailResponse): void {
    setTaskId(detail.task_id);
    setSourceType(detail.source_type === "record" ? "record" : "upload");
    setModelVersion(detail.m1_result?.model_version ?? "");
    setOriginalScores(detail.m1_result?.scores ?? null);
    setComment(detail.feedback?.comment ?? "");
    setInputMode(detail.feedback?.input_mode ?? "buttons");
    resetSwipeState();

    if (detail.feedback) {
      setCorrectedScores(detail.feedback.corrected_scores);
      setStep("feedback-complete");
      return;
    }
    if (detail.m1_result) {
      setCorrectedScores(detail.m1_result.scores);
      setStep("adjust-score");
      return;
    }
    setCorrectedScores(null);
    setStep(detail.audio_url ? "waiting-score" : "upload");
  }

  async function syncTaskFromBackend(targetTaskId: string): Promise<TaskDetailResponse | null> {
    try {
      const detail = await getTaskDetail(targetTaskId);
      applyTaskDetail(detail);
      persistActiveTaskId(detail.task_id);
      return detail;
    } catch {
      persistActiveTaskId("");
      return null;
    }
  }

  function getSwipeHint(skill: SkillName): string {
    if (activeSwipeSkill !== skill) {
      return "左右滑动调分，或点按两侧按钮微调";
    }
    const activeSteps = swipeAppliedStepsRef.current[skill];
    if (activeSteps > 0) {
      return `本次右滑已加 ${activeSteps} 分，松手后保留`;
    }
    if (activeSteps < 0) {
      return `本次左滑已减 ${Math.abs(activeSteps)} 分，松手后保留`;
    }
    return "继续左右滑动，每 36px 调整 1 分";
  }

  // 枚举可用麦克风；首次加载与设备变更时都会刷新。
  async function refreshMicrophones(): Promise<void> {
    if (!navigator.mediaDevices?.enumerateDevices) {
      return;
    }
    const devices = await navigator.mediaDevices.enumerateDevices();
    const next = devices
      .filter((device) => device.kind === "audioinput")
      .map((device, index) => ({
        deviceId: device.deviceId,
        label: device.label.trim() === "" ? `麦克风 ${index + 1}` : device.label
      }));
    setMicrophones(next);
    if (next.length === 0) {
      setSelectedDeviceId("");
      return;
    }
    setSelectedDeviceId((prev) => {
      if (prev && next.some((item) => item.deviceId === prev)) {
        return prev;
      }
      return next[0].deviceId;
    });
  }

  // 结束实时监看，释放音频上下文与动画帧。
  function stopRecordingMonitor(): void {
    if (monitorRafRef.current !== null) {
      cancelAnimationFrame(monitorRafRef.current);
      monitorRafRef.current = null;
    }
    if (monitorSourceRef.current) {
      monitorSourceRef.current.disconnect();
      monitorSourceRef.current = null;
    }
    if (monitorAnalyserRef.current) {
      monitorAnalyserRef.current.disconnect();
      monitorAnalyserRef.current = null;
    }
    if (monitorContextRef.current) {
      void monitorContextRef.current.close();
      monitorContextRef.current = null;
    }
  }

  // 启动实时监看：绘制波形并刷新 RMS/Peak 指标。
  function startRecordingMonitor(stream: MediaStream): void {
    stopRecordingMonitor();
    const audioContext = new AudioContext();
    const analyser = audioContext.createAnalyser();
    analyser.fftSize = 2048;
    analyser.smoothingTimeConstant = 0.76;
    const source = audioContext.createMediaStreamSource(stream);
    source.connect(analyser);
    monitorContextRef.current = audioContext;
    monitorAnalyserRef.current = analyser;
    monitorSourceRef.current = source;
    const samples = new Float32Array(analyser.fftSize);

    const render = () => {
      const currentAnalyser = monitorAnalyserRef.current;
      const canvas = waveCanvasRef.current;
      if (!currentAnalyser || !canvas) {
        return;
      }
      currentAnalyser.getFloatTimeDomainData(samples);
      let sumSquares = 0;
      let peak = 0;
      for (let index = 0; index < samples.length; index += 1) {
        const abs = Math.abs(samples[index]);
        if (abs > peak) {
          peak = abs;
        }
        sumSquares += samples[index] * samples[index];
      }
      const rms = Math.sqrt(sumSquares / Math.max(1, samples.length));
      setLiveRmsDb(20 * Math.log10(rms + 1e-12));
      setLivePeakDb(20 * Math.log10(peak + 1e-12));
      if (isRecording) {
        setRecordDurationMs(Date.now() - recordStartAtRef.current);
      }

      const ratio = window.devicePixelRatio || 1;
      const width = Math.max(1, Math.floor(canvas.clientWidth * ratio));
      const height = Math.max(1, Math.floor(canvas.clientHeight * ratio));
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }
      const ctx = canvas.getContext("2d");
      if (!ctx) {
        return;
      }
      ctx.clearRect(0, 0, width, height);
      ctx.fillStyle = "#f7fbff";
      ctx.fillRect(0, 0, width, height);
      ctx.strokeStyle = "#d6e4f5";
      ctx.lineWidth = 1 * ratio;
      ctx.beginPath();
      ctx.moveTo(0, height / 2);
      ctx.lineTo(width, height / 2);
      ctx.stroke();

      ctx.strokeStyle = "#4ca8ff";
      ctx.lineWidth = 2 * ratio;
      ctx.beginPath();
      for (let index = 0; index < samples.length; index += 1) {
        const x = (index / (samples.length - 1)) * width;
        const y = ((samples[index] + 1) / 2) * height;
        if (index === 0) {
          ctx.moveTo(x, y);
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
      monitorRafRef.current = requestAnimationFrame(render);
    };
    monitorRafRef.current = requestAnimationFrame(render);
  }

  useEffect(() => {
    // 页面加载时拉取设备列表，并监听插拔变化。
    void refreshMicrophones();
    if (!navigator.mediaDevices) {
      return;
    }
    const handleDeviceChange = () => {
      void refreshMicrophones();
    };
    navigator.mediaDevices.addEventListener("devicechange", handleDeviceChange);
    return () => {
      navigator.mediaDevices.removeEventListener("devicechange", handleDeviceChange);
    };
  }, []);

  useEffect(() => {
    // 恢复上一次未完成的任务，避免点击开始评分后若页面重载导致流程回退。
    const persistedTaskId = readPersistedTaskId();
    if (persistedTaskId.trim() === "") {
      setIsRestoringTask(false);
      return;
    }
    void (async () => {
      await syncTaskFromBackend(persistedTaskId);
      setIsRestoringTask(false);
    })();
  }, []);

  useEffect(() => {
    // 组件卸载时清理 URL 与媒体资源，避免内存泄露。
    return () => {
      if (recordPreviewUrl) {
        URL.revokeObjectURL(recordPreviewUrl);
      }
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }
      stopRecordingMonitor();
    };
  }, [recordPreviewUrl]);

  // 创建任务并上传音频：对应流程“上传/录音 -> waiting-score”。
  async function handleCreateAndUpload(): Promise<void> {
    if (!selectedFile) {
      return;
    }
    setErrorMessage("");
    setSuccessMessage("");
    setIsUploading(true);
    setStep("waiting-score");
    let nextTaskId = "";
    try {
      if (sourceType === "record" && recordTaskName.trim() === "") {
        setStep("upload");
        setErrorMessage("录音任务名称必填，请先填写后再提交。");
        return;
      }
      const taskName = buildTaskName(
        new Date(),
        sourceType === "record" ? recordTaskName : selectedFile.name
      );
      const createRes = await createTask({
        expert_id: EXPERT_ID,
        source_type: sourceType,
        filename: taskName,
        voice_part: UI_TO_API_VOICE_PART[voiceType]  //新增
      });
      nextTaskId = createRes.task_id;
      await uploadTaskAudio(nextTaskId, selectedFile);
      setTaskId(nextTaskId);
      persistActiveTaskId(nextTaskId);
      setSuccessMessage(`音频上传成功（任务名：${taskName}），等待主机侧 m1 模型评分。`);
    } catch (error) {
      if (nextTaskId !== "") {
        persistActiveTaskId("");
      }
      setTaskId("");
      setStep("upload");
      setErrorMessage(error instanceof Error ? error.message : "上传失败");
    } finally {
      setIsUploading(false);
    }
  }

  // 拉取 m1 模型评分并进入人工纠偏步骤。
  async function handleFetchScore(): Promise<void> {
    if (!taskId) {
      return;
    }
    setErrorMessage("");
    setIsFetchingScore(true);
    try {
      const scoreRes = await getTaskScore(taskId);
      setModelVersion(scoreRes.model_version);
      setOriginalScores(scoreRes.scores);
      setCorrectedScores(scoreRes.scores);
      resetSwipeState();
      setStep("adjust-score");
      persistActiveTaskId(taskId);
      setSuccessMessage("已获取 m1 初始评分，请进行专家纠偏。");
    } catch (error) {
      const taskDetail = await syncTaskFromBackend(taskId);
      if (taskDetail) {
        if (taskDetail.m1_result) {
          setSuccessMessage("已同步到最新评分结果，请进行专家纠偏。");
          return;
        }
        const taskStatusText = TASK_STATUS_LABEL[taskDetail.status];
        setErrorMessage(
          `当前任务尚未返回评分结果（后端状态：${taskStatusText}），请稍后重试。`
        );
        return;
      }
      setErrorMessage(error instanceof Error ? error.message : "获取评分失败");
    } finally {
      setIsFetchingScore(false);
    }
  }

  // 提交人工纠偏结果，供主机拉取用于 m2 训练。
  async function handleSubmitFeedback(): Promise<void> {
    if (!taskId || !originalScores || !correctedScores || !deltaScores) {
      return;
    }
    setStep("submitting-feedback");
    setErrorMessage("");
    setIsSubmittingFeedback(true);
    try {
      await submitFeedback(taskId, {
        expert_id: EXPERT_ID,
        input_mode: inputMode,
        original_scores: originalScores,
        corrected_scores: correctedScores,
        delta: deltaScores,
        comment: comment.trim() === "" ? undefined : comment.trim(),
        client_ts: new Date().toISOString()
      });
      setStep("feedback-complete");
      persistActiveTaskId(taskId);
      setSuccessMessage("纠偏提交成功，主机侧可拉取反馈进入 m2 训练。");
    } catch (error) {
      setStep("adjust-score");
      setErrorMessage(error instanceof Error ? error.message : "提交纠偏失败");
    } finally {
      setIsSubmittingFeedback(false);
    }
  }

  // 启动录音：申请设备、开始缓存数据、开启实时监看。
  async function startRecording(): Promise<void> {
    if (isRecording) {
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      setErrorMessage("当前浏览器不支持录音接口");
      return;
    }
    if (typeof MediaRecorder === "undefined") {
      setErrorMessage("当前浏览器不支持 MediaRecorder");
      return;
    }
    try {
      setErrorMessage("");
      setSuccessMessage("");
      setQaReport(null);
      setRecordDurationMs(0);
      setLiveRmsDb(Number.NEGATIVE_INFINITY);
      setLivePeakDb(Number.NEGATIVE_INFINITY);
      setSelectedFile(null);
      clearScoringState();
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          deviceId: selectedDeviceId ? { exact: selectedDeviceId } : undefined,
          channelCount: 2,
          sampleRate: 44100,
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false
        }
      });
      streamRef.current = stream;
      await refreshMicrophones();
      chunksRef.current = [];
      const mimeType = chooseRecordingMimeType();
      const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      recorderRef.current = recorder;
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          chunksRef.current.push(event.data);
        }
      };
      recorder.onstop = async () => {
        setIsAnalyzing(true);
        try {
          const rawBlob = new Blob(chunksRef.current, { type: recorder.mimeType || "audio/webm" });
          const decoded = await decodeBlobToAudioBuffer(rawBlob);
          const resampled = await resampleAudioBuffer(decoded, 44100);
          const report = analyzeRecordingQuality(resampled);
          const wavBlob = encodeWav24(resampled);
          const filename = `record_${Date.now()}_44100_24bit.wav`;
          const wavFile = new File([wavBlob], filename, { type: "audio/wav" });
          if (recordPreviewUrl) {
            URL.revokeObjectURL(recordPreviewUrl);
          }
          setRecordPreviewUrl(URL.createObjectURL(wavBlob));
          setSelectedFile(wavFile);
          setSourceType("record");
          setQaReport(report);
          if (report.passed) {
            setSuccessMessage("录音质检通过，已转换为 44100Hz / 24bit WAV，可直接提交任务。");
          } else {
            setErrorMessage("录音质检未通过，请根据提示重录。");
          }
        } catch (error) {
          setErrorMessage(error instanceof Error ? error.message : "录音处理失败");
        } finally {
          setIsRecording(false);
          setIsAnalyzing(false);
          stopRecordingMonitor();
          if (streamRef.current) {
            streamRef.current.getTracks().forEach((track) => track.stop());
            streamRef.current = null;
          }
          chunksRef.current = [];
        }
      };
      recorder.onerror = () => {
        setIsRecording(false);
        setIsAnalyzing(false);
        stopRecordingMonitor();
        setErrorMessage("录音发生错误，请重试");
      };
      recorder.start();
      startRecordingMonitor(stream);
      recordStartAtRef.current = Date.now();
      setIsRecording(true);
      setSourceType("record");
      setSuccessMessage("录音中...");
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "无法启动录音");
      setIsRecording(false);
    }
  }

  // 停止录音：触发 onstop 做 WAV 转码与质检。
  function stopRecording(): void {
    const recorder = recorderRef.current;
    if (recorder && recorder.state !== "inactive") {
      recorder.stop();
      setSuccessMessage("录音已停止，正在生成 WAV...");
      return;
    }
    if (!streamRef.current) {
      return;
    }
    streamRef.current.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    setIsRecording(false);
    stopRecordingMonitor();
    setSuccessMessage("录音已停止。");
  }

  // 一键回到初始态，同时清理进行中的录音与资源。
  function resetAll(): void {
    setSelectedFile(null);
    setTaskId("");
    setModelVersion("");
    setOriginalScores(null);
    setCorrectedScores(null);
    setStep("upload");
    setErrorMessage("");
    setSuccessMessage("");
    setComment("");
    setInputMode("buttons");
    setQaReport(null);
    setRecordTaskName("");
    setRecordDurationMs(0);
    setLiveRmsDb(Number.NEGATIVE_INFINITY);
    setLivePeakDb(Number.NEGATIVE_INFINITY);
    setIsAnalyzing(false);
    setIsUploading(false);
    setIsFetchingScore(false);
    setIsSubmittingFeedback(false);
    setIsRestoringTask(false);
    persistActiveTaskId("");
    if (recorderRef.current && recorderRef.current.state !== "inactive") {
      recorderRef.current.stop();
    }
    setIsRecording(false);
    resetSwipeState();
    if (recordPreviewUrl) {
      URL.revokeObjectURL(recordPreviewUrl);
      setRecordPreviewUrl("");
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    stopRecordingMonitor();
  }

  function handleButtonAdjustment(skill: SkillName, direction: -1 | 1): void {
    if (step !== "adjust-score") {
      return;
    }
    resetSwipeState();
    setInputMode("buttons");
    setCorrectedScores((prev) => {
      if (!prev) {
        return prev;
      }
      return {
        ...prev,
        [skill]: clampScore(prev[skill] + direction)
      };
    });
  }

  function handleSwipePointerDown(skill: SkillName, event: ReactPointerEvent<HTMLDivElement>): void {
    if (!correctedScores || step !== "adjust-score") {
      return;
    }
    event.currentTarget.setPointerCapture(event.pointerId);
    swipeStartXRef.current[skill] = event.clientX;
    swipeStartScoreRef.current[skill] = correctedScores[skill];
    swipeAppliedStepsRef.current[skill] = 0;
    setActiveSwipeSkill(skill);
    setActiveSwipeOffset(0);
  }

  function handleSwipePointerMove(skill: SkillName, event: ReactPointerEvent<HTMLDivElement>): void {
    const startX = swipeStartXRef.current[skill];
    const startScore = swipeStartScoreRef.current[skill];
    if (startX === null || startScore === null || step !== "adjust-score") {
      return;
    }
    const deltaX = event.clientX - startX;
    const nextOffset = Math.max(-MAX_SWIPE_OFFSET, Math.min(MAX_SWIPE_OFFSET, deltaX));
    setActiveSwipeOffset(nextOffset);
    const nextSteps = deltaX > 0 ? Math.floor(deltaX / SWIPE_STEP_PX) : Math.ceil(deltaX / SWIPE_STEP_PX);
    const allowedSteps = Math.max(MIN_SCORE - startScore, Math.min(MAX_SCORE - startScore, nextSteps));
    if (allowedSteps === swipeAppliedStepsRef.current[skill]) {
      return;
    }
    swipeAppliedStepsRef.current[skill] = allowedSteps;
    setInputMode("swipe");
    setCorrectedScores((prev) => {
      if (!prev) {
        return prev;
      }
      return {
        ...prev,
        [skill]: clampScore(startScore + allowedSteps)
      };
    });
  }

  function handleSwipePointerEnd(skill: SkillName, event: ReactPointerEvent<HTMLDivElement>): void {
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    swipeStartXRef.current[skill] = null;
    swipeStartScoreRef.current[skill] = null;
    swipeAppliedStepsRef.current[skill] = 0;
    setActiveSwipeSkill((prev) => (prev === skill ? null : prev));
    setActiveSwipeOffset(0);
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <div className="brand-wrap">
          <div className="brand-logo">♪</div>
          <div className="brand-text">Vocal RL</div>
        </div>
        <div className="admin-chip">系统管理员</div>
      </header>

      <section className="hero">
        <h1>强化学习评分系统</h1>
        <p>上传音频或录音后开始评分，再进行人工纠偏与保存</p>
      </section>

      <section className="panel">
        <div className="panel-title">控制台</div>
        <div className="panel-subtitle">支持上传音频或移动端录音，录后质检通过后再发起评分。</div>
        <div className="voice-group">
          {VOICE_OPTIONS.map((item) => (
            <button
              key={item}
              className={voiceType === item ? "voice-btn active" : "voice-btn"}
              onClick={() => setVoiceType(item)}
            >
              {item}
            </button>
          ))}
        </div>
        <div className="source-group">
          <button
            className={sourceType === "record" ? "secondary-btn active" : "secondary-btn"}
            onClick={() => {
              void startRecording();
            }}
            disabled={isRecording}
          >
            开始录音
          </button>
          <button className="stop-btn" onClick={stopRecording} disabled={!isRecording}>
            停止录音
          </button>
          <button
            className={sourceType === "upload" ? "secondary-btn active" : "secondary-btn"}
            onClick={() => {
              setSourceType("upload");
              if (isRecording) {
                stopRecording();
              }
            }}
          >
            上传音频
          </button>
          <label className="file-picker">
            <span>{selectedFile && sourceType === "upload" ? `已选择：${selectedFile.name}` : "选择音频文件"}</span>
            <input
              type="file"
              accept="audio/*"
              onChange={(event) => {
                setSelectedFile(event.target.files?.[0] ?? null);
                setSourceType("upload");
                setQaReport(null);
                setRecordTaskName("");
                clearScoringState();
              }}
            />
          </label>
          {sourceType === "record" ? (
            <div className="field-stack source-meta-field">
              <label htmlFor="record-task-name">录音任务名称</label>
              <input
                id="record-task-name"
                type="text"
                value={recordTaskName}
                onChange={(event) => setRecordTaskName(event.target.value)}
                placeholder="录音任务名称（必填）"
                maxLength={48}
              />
            </div>
          ) : null}
        </div>
        {sourceType === "record" && recordTaskName.trim() === "" ? (
          <div className="record-meta">
            <span>请先填写录音任务名称，再提交音频任务</span>
          </div>
        ) : null}
        <div className="device-row">
          <select value={selectedDeviceId} onChange={(event) => setSelectedDeviceId(event.target.value)}>
            {microphones.length === 0 ? <option value="">未检测到麦克风设备</option> : null}
            {microphones.map((item) => (
              <option value={item.deviceId} key={item.deviceId}>
                {item.label}
              </option>
            ))}
          </select>
          <button className="secondary-btn" onClick={() => void refreshMicrophones()}>
            刷新设备
          </button>
          <span>当前设备：{selectedDeviceLabel}</span>
        </div>
        <div className="wave-panel">
          <canvas ref={waveCanvasRef} className="wave-canvas" />
          <div className="wave-stats">
            <span>{isRecording ? `REC ${formatDuration(recordDurationMs)}` : "录音待机"}</span>
            <span>RMS: {formatDb(liveRmsDb)}</span>
            <span>Peak: {formatDb(livePeakDb)}</span>
          </div>
        </div>
        {qaReport ? (
          <div className={qaReport.passed ? "qa-panel qa-pass" : "qa-panel qa-fail"}>
            {qaReport.metrics.map((metric) => (
              <div className="qa-item" key={metric.key}>
                <strong>{metric.label}</strong>
                <span>{metric.value}</span>
                <em>{metric.passed ? "通过" : "未通过"}</em>
              </div>
            ))}
          </div>
        ) : null}
        {recordPreviewUrl ? (
          <div className="record-meta">
            <audio controls src={recordPreviewUrl} />
            <span>已生成 44100Hz / 24bit WAV</span>
          </div>
        ) : null}
        {sourceType === "record" ? (
          <div className="record-meta">
            <span>提交后任务名格式：提交时间-录音任务名称</span>
          </div>
        ) : null}
        <div className="action-row">
          <button className="primary-btn" disabled={!canSubmitUpload} onClick={handleCreateAndUpload}>
            {isUploading
              ? "提交中..."
              : sourceType === "record" && recordTaskName.trim() === ""
                ? "请先填写任务名"
                : "提交音频任务"}
          </button>
          <button className="accent-btn" disabled={taskId === "" || isFetchingScore} onClick={handleFetchScore}>
            {isFetchingScore ? "评分获取中..." : "开始评分"}
          </button>
          <button className="ghost-btn" onClick={resetAll}>
            清空
          </button>
        </div>
        <div className="status-row">
          <div className="status-item">
            <small>状态</small>
            <strong>{STEP_LABEL[step]}</strong>
          </div>
          <div className="status-item">
            <small>任务</small>
            <strong>{taskId || "-"}</strong>
          </div>
          <div className="status-item">
            <small>模型</small>
            <strong>{modelVersion || "-"}</strong>
          </div>
        </div>
      </section>

      <section className="panel">
        <div className="panel-title">评分可视化</div>
        {!originalScores ? (
          <div className="empty-state">上传并开始评分后，将展示模型输出的 10 项技巧分数</div>
        ) : (
          <div className="score-chart-scroll">
            <div className="score-chart">
              {orderedSkills.map((skill) => (
                <div className="score-col" key={`bar-${skill}`}>
                  <div className="score-col-track">
                    <div
                      className="score-col-fill"
                      style={{
                        height: `${(originalScores[skill] / 5) * 100}%`,
                        background: SKILL_META[skill].color
                      }}
                    />
                  </div>
                  <div className="score-col-value">{originalScores[skill]}</div>
                  <div className="score-col-label">
                    <span>{SKILL_META[skill].zh}</span>
                    <small>{SKILL_META[skill].en}</small>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </section>

      <section className="panel">
        <div className="panel-title">人工评分</div>
        <div className="panel-subtitle">移动端支持横向滑动快调，桌面端可继续使用按钮微调。</div>
        {!correctedScores ? (
          <div className="empty-state">请先获取模型评分结果，再进行人工纠偏</div>
        ) : (
          <>
            <div className="manual-grid">
              {orderedSkills.map((skill) => (
                <div
                  className={activeSwipeSkill === skill ? "manual-card swipe-active" : "manual-card"}
                  key={`manual-${skill}`}
                  style={
                    activeSwipeSkill === skill
                      ? ({ "--swipe-offset": `${activeSwipeOffset}px` } as CSSProperties)
                      : undefined
                  }
                  onPointerDown={(event) => handleSwipePointerDown(skill, event)}
                  onPointerMove={(event) => handleSwipePointerMove(skill, event)}
                  onPointerUp={(event) => handleSwipePointerEnd(skill, event)}
                  onPointerCancel={(event) => handleSwipePointerEnd(skill, event)}
                >
                  <div className="manual-head">
                    <span>{SKILL_META[skill].zh}</span>
                    <small>{SKILL_META[skill].en}</small>
                  </div>
                  <div className="manual-score-group">
                    <button
                      className="score-adjust-btn"
                      type="button"
                      aria-label={`${SKILL_META[skill].zh} 减分`}
                      disabled={correctedScores[skill] <= MIN_SCORE || step !== "adjust-score"}
                      onPointerDown={(event) => event.stopPropagation()}
                      onClick={(event) => {
                        event.stopPropagation();
                        handleButtonAdjustment(skill, -1);
                      }}
                    >
                      −
                    </button>
                    <div className="manual-score-block">
                      <div className="manual-score">{correctedScores[skill]}</div>
                      <div className="manual-score-range">范围 {MIN_SCORE}-{MAX_SCORE}</div>
                    </div>
                    <button
                      className="score-adjust-btn"
                      type="button"
                      aria-label={`${SKILL_META[skill].zh} 加分`}
                      disabled={correctedScores[skill] >= MAX_SCORE || step !== "adjust-score"}
                      onPointerDown={(event) => event.stopPropagation()}
                      onClick={(event) => {
                        event.stopPropagation();
                        handleButtonAdjustment(skill, 1);
                      }}
                    >
                      +
                    </button>
                  </div>
                  <div className="manual-swipe-tip">
                    {getSwipeHint(skill)}
                  </div>
                  <div className="manual-diff">
                    原始 {originalScores?.[skill] ?? "-"} / 修正 {correctedScores[skill]} / Δ{" "}
                    {deltaScores?.[skill] ?? "-"}
                  </div>
                </div>
              ))}
            </div>
            <textarea
              className="comment-box"
              placeholder="可输入人工评分备注..."
              value={comment}
              onChange={(event) => setComment(event.target.value)}
            />
            <button
              className="primary-btn"
              disabled={!canSubmitFeedback || step !== "adjust-score"}
              onClick={handleSubmitFeedback}
            >
              {isSubmittingFeedback ? "保存中..." : "保存评价"}
            </button>
          </>
        )}
      </section>

      <section className="panel small-panel">
        <div className="panel-title">保存与历史记录</div>
        <div className="history-item">
          <span>记录数：{taskId ? 1 : 0}</span>
          <span>最新任务：{taskId || "-"}</span>
          <span>输入方式：{inputMode}</span>
          <span>当前声部：{voiceType}</span>
        </div>
      </section>

      {deltaScores ? (
        <section className="panel">
          <div className="panel-title">纠偏对比 JSON</div>
          <pre>{JSON.stringify({ originalScores, correctedScores, deltaScores }, null, 2)}</pre>
        </section>
      ) : null}

      {errorMessage ? <section className="panel error">{errorMessage}</section> : null}
      {successMessage ? <section className="panel success">{successMessage}</section> : null}
    </main>
  );
}
