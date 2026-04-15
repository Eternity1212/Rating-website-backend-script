from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import requests

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

SKILLS: tuple[str, ...] = (
    "vibrato",
    "throat",
    "position",
    "open",
    "clean",
    "resonate",
    "unify",
    "falsetto",
    "chest",
    "nasal",
)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "host_mvp_config.json"
REPO_ROOT = Path(__file__).resolve().parents[2]
POLICY_INFERENCE_SCRIPT = Path(__file__).resolve().parent / "policy_model_inference.py"
POLICY_MODEL_FILENAMES = ("policy_model.pth",)

VOICE_PART_MODEL_DIRS: dict[str, str] = {
    "sopran": "Sopran",
    "mezzo": "Mezzo",
    "tenor": "Tenor",
    "baritone": "Baritone",
}

VOICE_PART_ALIASES: dict[str, str] = {
    "sopran": "sopran",
    "soprano": "sopran",
    "mezzo": "mezzo",
    "tenor": "tenor",
    "baritone": "baritone",
}

DEFAULT_MODEL_CONFIG: dict[str, Any] = {
    "num_classes": 50,
    "input_size": 1,
    "embd_dim": 2560,
    "growth_rate": 64,
    "bn_size": 4,
    "init_channels": 128,
    "config_str": "batchnorm-relu",
}


@dataclass(frozen=True)
class HostMvpConfig:
    config_path: Path
    base_url: str
    host_token: str
    host_id: str
    model_version: str
    capability: str
    max_items: int
    interval_sec: float
    request_timeout_sec: float
    max_retries: int
    inference_mode: str
    voice_part: str
    fixed_scores: dict[str, int]
    policy_model_root: Path | None
    model_weights_path: Path | None
    model_config_path: Path | None
    conda_env: str | None
    device: str
    model_timeout_sec: float
    download_root: Path
    inference_result_root: Path
    feedback_root: Path
    feedback_manifest: Path
    heartbeat_path: Path
    download_feedback_audio: bool
    auto_submit_result: bool
    auto_ack_feedback: bool
    include_acked_feedback: bool


class HostMvpError(RuntimeError):
    pass


@dataclass(frozen=True)
class ScoreBuildResult:
    scores: dict[str, int]
    model_version: str | None = None
    resolved_voice_part: str | None = None
    checkpoint_path: Path | None = None


def _resolve_path(config_path: Path, raw_path: str) -> Path:
    path = Path(raw_path).expanduser()
    if path.is_absolute():
        return path
    return (config_path.parent / path).resolve()


def _to_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _resolve_optional_path(config_path: Path, raw_path: Any) -> Path | None:
    cleaned = str(raw_path or "").strip()
    if cleaned == "":
        return None
    return _resolve_path(config_path, cleaned)


def _normalize_scores(scores: dict[str, Any]) -> dict[str, int]:
    if not isinstance(scores, dict):
        raise HostMvpError("scores 必须是对象")
    normalized = {key.strip().lower(): int(value) for key, value in scores.items()}
    missing = [skill for skill in SKILLS if skill not in normalized]
    if missing:
        raise HostMvpError(f"scores 缺少字段: {', '.join(missing)}")

    result = {skill: normalized[skill] for skill in SKILLS}
    invalid = {skill: score for skill, score in result.items() if score < 1 or score > 5}
    if invalid:
        detail = ", ".join(f"{skill}={score}" for skill, score in invalid.items())
        raise HostMvpError(f"scores 超出 1-5 范围: {detail}")
    return result


def normalize_voice_part(raw_voice_part: str | None, *, default: str | None = None) -> str:
    cleaned = str(raw_voice_part or "").strip().lower()
    if cleaned in VOICE_PART_ALIASES:
        return VOICE_PART_ALIASES[cleaned]
    if default is not None:
        fallback = str(default).strip().lower()
        if fallback in VOICE_PART_ALIASES:
            return VOICE_PART_ALIASES[fallback]
    supported = ", ".join(sorted(VOICE_PART_MODEL_DIRS))
    raise HostMvpError(f"不支持的 voice_part: {raw_voice_part!r}，当前仅支持 {supported}")


def _canonical_model_dir(voice_part: str) -> str:
    normalized = normalize_voice_part(voice_part)
    return VOICE_PART_MODEL_DIRS[normalized]


def _load_model_shape_config(model_config_path: Path | None) -> dict[str, Any]:
    config = dict(DEFAULT_MODEL_CONFIG)
    if model_config_path is None:
        return config

    try:
        import yaml
    except ImportError as exc:
        raise HostMvpError("缺少 PyYAML，无法读取 inference.model_config_path") from exc

    try:
        payload = yaml.safe_load(model_config_path.read_text(encoding="utf-8")) or {}
    except FileNotFoundError as exc:
        raise HostMvpError(f"未找到模型配置文件: {model_config_path}") from exc
    except Exception as exc:
        raise HostMvpError(f"读取模型配置失败: {model_config_path} ({exc})") from exc

    if not isinstance(payload, dict):
        raise HostMvpError(f"模型配置格式无效: {model_config_path}")

    for key in DEFAULT_MODEL_CONFIG:
        if key in payload:
            config[key] = payload[key]
    return config


def _resolve_policy_checkpoint(config: HostMvpConfig, voice_part: str) -> Path:
    if config.policy_model_root is not None:
        model_dir = config.policy_model_root / _canonical_model_dir(voice_part)
        for filename in POLICY_MODEL_FILENAMES:
            checkpoint_path = model_dir / filename
            if checkpoint_path.exists():
                return checkpoint_path
        raise HostMvpError(f"未找到 {voice_part} 对应的 policy checkpoint: {model_dir}")

    if config.model_weights_path is not None and config.model_weights_path.exists():
        return config.model_weights_path

    raise HostMvpError(
        "inference.mode=model 需要配置 inference.policy_model_root，"
        "或至少提供存在的 inference.model_weights_path"
    )


def _build_policy_inference_command(
    config: HostMvpConfig,
    *,
    audio_path: Path,
    voice_part: str,
    checkpoint_path: Path,
) -> tuple[list[str], dict[str, str]]:
    env = os.environ.copy()
    if config.conda_env:
        env.setdefault("CONDA_NO_PLUGINS", "1")
        command = ["conda", "run", "-n", config.conda_env, "python3", str(POLICY_INFERENCE_SCRIPT)]
    else:
        command = [sys.executable, str(POLICY_INFERENCE_SCRIPT)]

    command.extend(
        [
            "--audio-path",
            str(audio_path),
            "--voice-part",
            voice_part,
            "--checkpoint-path",
            str(checkpoint_path),
            "--device",
            config.device,
        ]
    )
    if config.model_config_path is not None:
        command.extend(["--model-config-path", str(config.model_config_path)])
    return command, env


def _extract_json_object(stdout_text: str) -> dict[str, Any]:
    for line in reversed(stdout_text.splitlines()):
        candidate = line.strip()
        if candidate == "":
            continue
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    raise HostMvpError("policy model 子进程未输出可解析的 JSON")


def _run_policy_inference(
    config: HostMvpConfig,
    audio_path: Path,
    voice_part: str,
) -> ScoreBuildResult:
    normalized_voice_part = normalize_voice_part(voice_part, default=config.voice_part)
    checkpoint_path = _resolve_policy_checkpoint(config, normalized_voice_part)
    command, env = _build_policy_inference_command(
        config,
        audio_path=audio_path,
        voice_part=normalized_voice_part,
        checkpoint_path=checkpoint_path,
    )

    log(
        "policy_inference_started",
        audio_path=str(audio_path),
        voice_part=normalized_voice_part,
        checkpoint_path=str(checkpoint_path),
        conda_env=config.conda_env,
    )

    try:
        result = subprocess.run(
            command,
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=config.model_timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise HostMvpError(f"policy model 推理超时: {config.model_timeout_sec} 秒") from exc

    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip() or f"exit_code={result.returncode}"
        raise HostMvpError(f"policy model 推理失败: {detail}")

    payload = _extract_json_object(result.stdout)
    if "error" in payload:
        raise HostMvpError(f"policy model 推理失败: {payload['error']}")

    scores = _normalize_scores(payload.get("scores", {}))
    resolved_voice_part = normalize_voice_part(payload.get("resolved_voice_part"), default=normalized_voice_part)

    returned_checkpoint_raw = str(payload.get("checkpoint_path", "")).strip()
    resolved_checkpoint = Path(returned_checkpoint_raw).expanduser() if returned_checkpoint_raw else checkpoint_path
    if not resolved_checkpoint.is_absolute():
        resolved_checkpoint = (REPO_ROOT / resolved_checkpoint).resolve()

    log(
        "policy_inference_finished",
        audio_path=str(audio_path),
        voice_part=resolved_voice_part,
        checkpoint_path=str(resolved_checkpoint),
        returncode=result.returncode,
    )

    resolved_version = f"{config.model_version}:{resolved_voice_part}:{resolved_checkpoint.parent.name}"
    return ScoreBuildResult(
        scores=scores,
        model_version=resolved_version,
        resolved_voice_part=resolved_voice_part,
        checkpoint_path=resolved_checkpoint,
    )


def load_config(config_path: str | None = None) -> HostMvpConfig:
    path = Path(config_path).expanduser().resolve() if config_path else DEFAULT_CONFIG_PATH
    payload = json.loads(path.read_text(encoding="utf-8"))
    api = payload.get("api", {})
    polling = payload.get("polling", {})
    inference = payload.get("inference", {})
    storage = payload.get("storage", {})
    submit = payload.get("submit", {})
    return HostMvpConfig(
        config_path=path,
        base_url=str(api.get("base_url", "")).rstrip("/"),
        host_token=str(api.get("host_token", "")).strip(),
        host_id=str(api.get("host_id", "host_local_mvp")).strip() or "host_local_mvp",
        model_version=str(api.get("model_version", "m1-mock-local")).strip() or "m1-mock-local",
        capability=str(api.get("capability", "vocal_analysis_valentin")).strip()
        or "vocal_analysis_valentin",
        max_items=max(1, int(polling.get("max_items", 1))),
        interval_sec=max(0.2, float(polling.get("interval_sec", 2))),
        request_timeout_sec=max(1, float(polling.get("request_timeout_sec", 20))),
        max_retries=max(1, int(polling.get("max_retries", 3))),
        inference_mode=str(inference.get("mode", "fixed")).strip().lower() or "fixed",
        voice_part=normalize_voice_part(str(inference.get("voice_part", "sopran")).strip() or "sopran"),
        fixed_scores=_normalize_scores(inference.get("fixed_scores", {})),
        policy_model_root=_resolve_optional_path(path, inference.get("policy_model_root")),
        model_weights_path=_resolve_optional_path(path, inference.get("model_weights_path")),
        model_config_path=_resolve_optional_path(path, inference.get("model_config_path")),
        conda_env=str(inference.get("conda_env", "")).strip() or None,
        device=str(inference.get("device", "cpu")).strip() or "cpu",
        model_timeout_sec=max(1.0, float(inference.get("model_timeout_sec", 300))),
        download_root=_resolve_path(config_path=path, raw_path=str(storage.get("download_root", "../outputs/host_mvp/audio"))),
        inference_result_root=_resolve_path(
            config_path=path,
            raw_path=str(storage.get("inference_result_root", "../outputs/host_mvp/inference")),
        ),
        feedback_root=_resolve_path(config_path=path, raw_path=str(storage.get("feedback_root", "../outputs/host_mvp/feedback"))),
        feedback_manifest=_resolve_path(
            config_path=path,
            raw_path=str(storage.get("feedback_manifest", "../outputs/host_mvp/feedback/manifest.jsonl")),
        ),
        heartbeat_path=_resolve_path(
            config_path=path,
            raw_path=str(storage.get("heartbeat_path", "../outputs/host_mvp/heartbeat.json")),
        ),
        download_feedback_audio=_to_bool(storage.get("download_feedback_audio"), True),
        auto_submit_result=_to_bool(submit.get("auto_submit_result"), True),
        auto_ack_feedback=_to_bool(submit.get("auto_ack_feedback"), True),
        include_acked_feedback=_to_bool(submit.get("include_acked_feedback"), True),
    )


def ensure_config_ready(config: HostMvpConfig) -> None:
    if config.base_url == "":
        raise HostMvpError("api.base_url 未配置")
    if config.host_token == "":
        raise HostMvpError("api.host_token 未配置")
    if config.inference_mode == "model":
        if config.policy_model_root is None and config.model_weights_path is None:
            raise HostMvpError(
                "inference.mode=model 需要配置 inference.policy_model_root，"
                "或至少提供 inference.model_weights_path"
            )
        if config.policy_model_root is not None and not config.policy_model_root.exists():
            raise HostMvpError(f"policy_model_root 不存在: {config.policy_model_root}")
        if config.model_config_path is not None and not config.model_config_path.exists():
            raise HostMvpError(f"model_config_path 不存在: {config.model_config_path}")
        if not POLICY_INFERENCE_SCRIPT.exists():
            raise HostMvpError(f"policy 推理脚本不存在: {POLICY_INFERENCE_SCRIPT}")
        if config.conda_env and shutil.which("conda") is None:
            raise HostMvpError("未找到 conda，可移除 inference.conda_env 或安装 conda")
        _resolve_policy_checkpoint(config, config.voice_part)
    config.download_root.mkdir(parents=True, exist_ok=True)
    config.inference_result_root.mkdir(parents=True, exist_ok=True)
    config.feedback_root.mkdir(parents=True, exist_ok=True)
    config.feedback_manifest.parent.mkdir(parents=True, exist_ok=True)
    config.heartbeat_path.parent.mkdir(parents=True, exist_ok=True)


def now_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def log(event: str, **fields: Any) -> None:
    payload = {"ts": now_iso(), "event": event, **fields}
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def create_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"Content-Type": "application/json"})
    return session


def request_json(
    session: requests.Session,
    config: HostMvpConfig,
    method: str,
    path: str,
    *,
    json_body: dict[str, Any] | None = None,
) -> Any:
    url = urljoin(f"{config.base_url}/", path.lstrip("/"))
    last_error: Exception | None = None
    for attempt in range(1, config.max_retries + 1):
        try:
            response = session.request(
                method=method,
                url=url,
                json=json_body,
                headers={"X-Host-Token": config.host_token},
                timeout=config.request_timeout_sec,
            )
            if response.status_code >= 400:
                raise HostMvpError(f"{response.status_code} {response.text}")
            return response.json()
        except (requests.RequestException, HostMvpError) as exc:
            last_error = exc
            if isinstance(exc, HostMvpError) and str(exc).startswith(("400", "401", "403", "404", "409", "422")):
                raise
            if attempt >= config.max_retries:
                break
            time.sleep(min(8.0, 0.5 * (2 ** (attempt - 1))))
    raise HostMvpError(str(last_error) if last_error else "request failed")


def download_audio(
    session: requests.Session,
    config: HostMvpConfig,
    *,
    task_key: str,
    audio_url: str,
    target_root: Path | None = None,
) -> Path:
    root = target_root or config.download_root
    target_dir = root / datetime.now(tz=timezone.utc).strftime("%Y/%m/%d") / task_key
    target_dir.mkdir(parents=True, exist_ok=True)
    filename = Path(audio_url).name or f"{task_key}.wav"
    target_path = target_dir / filename
    url = urljoin(f"{config.base_url}/", audio_url.lstrip("/"))
    response = session.get(
        url,
        headers={"X-Host-Token": config.host_token},
        timeout=config.request_timeout_sec,
    )
    if response.status_code >= 400:
        raise HostMvpError(f"下载音频失败: {response.status_code} {response.text}")
    target_path.write_bytes(response.content)
    return target_path


def build_scores(
    config: HostMvpConfig,
    task_id: str,
    *,
    local_audio_path: Path | None = None,
    voice_part: str | None = None,
) -> ScoreBuildResult:
    if config.inference_mode == "fixed":
        return ScoreBuildResult(scores=dict(config.fixed_scores))
    if config.inference_mode == "seeded":
        seed = sum(ord(char) for char in task_id)
        return ScoreBuildResult(scores={skill: ((seed + index) % 5) + 1 for index, skill in enumerate(SKILLS)})
    if config.inference_mode == "model":
        if local_audio_path is None:
            raise HostMvpError("inference.mode=model 需要本地音频路径")
        return _run_policy_inference(config, local_audio_path, voice_part or config.voice_part)
    raise HostMvpError(f"不支持的 inference.mode: {config.inference_mode}")


def append_jsonl(file_path: Path, payload: dict[str, Any]) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(payload, ensure_ascii=False) + "\n")


def upsert_jsonl(file_path: Path, key: str, payload: dict[str, Any]) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    key_value = payload.get(key)
    rows: list[dict[str, Any]] = []
    replaced = False

    if file_path.exists():
        with file_path.open("r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue
                current = json.loads(line)
                if current.get(key) == key_value:
                    rows.append(payload)
                    replaced = True
                else:
                    rows.append(current)

    if not replaced:
        rows.append(payload)

    with file_path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(file_path: Path, payload: dict[str, Any]) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_heartbeat(config: HostMvpConfig, phase: str, details: dict[str, Any]) -> None:
    payload = {"ts": now_iso(), "phase": phase, "host_id": config.host_id, **details}
    write_json(config.heartbeat_path, payload)
