from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from host_mvp_common import (
    HostMvpError,
    build_scores,
    create_session,
    download_audio,
    ensure_config_ready,
    load_config,
    log,
    request_json,
    upsert_jsonl,
    write_heartbeat,
    write_json,
)


def _build_result_artifact_path(base_root: Path, task_id: str) -> Path:
    dated_root = base_root / datetime.now(tz=timezone.utc).strftime("%Y/%m/%d") / task_id
    dated_root.mkdir(parents=True, exist_ok=True)
    return dated_root / "result_payload.json"


def run_once(config_path: str | None = None) -> int:
    config = load_config(config_path)
    ensure_config_ready(config)
    session = create_session()
    response = request_json(
        session,
        config,
        "POST",
        "/api/v1/host/inference/poll",
        json_body={
            "host_id": config.host_id,
            "capability": config.capability,
            "max_items": config.max_items,
        },
    )
    items = response.get("items", [])
    if not items:
        log("inference_no_tasks", host_id=config.host_id)
        write_heartbeat(config, "idle", {"inference_done": 0})
        return 0

    completed = 0
    failed = 0
    for item in items:
        task_id = str(item["task_id"])
        lease_id = str(item["lease_id"])
        audio_url = str(item["audio_url"])
        voice_part = str(item.get("voice_part") or config.voice_part)
        artifact_path = _build_result_artifact_path(config.inference_result_root, task_id)
        local_audio: Path | None = None
        try:
            started = time.perf_counter()
            local_audio = download_audio(session, config, task_key=task_id, audio_url=audio_url)
            score_result = build_scores(
                config,
                task_id,
                local_audio_path=local_audio,
                voice_part=voice_part,
            )
            latency_ms = max(1, int((time.perf_counter() - started) * 1000))
            payload = {
                "host_id": config.host_id,
                "lease_id": lease_id,
                "model_version": score_result.model_version or config.model_version,
                "scores": score_result.scores,
                "latency_ms": latency_ms,
                "trace_id": f"trace_{uuid4().hex[:12]}",
            }
            artifact = {
                "task_id": task_id,
                "audio_url": audio_url,
                "local_audio_path": str(local_audio),
                "voice_part": voice_part,
                "resolved_voice_part": score_result.resolved_voice_part or voice_part,
                "checkpoint_path": str(score_result.checkpoint_path) if score_result.checkpoint_path else None,
                "submitted_at": None,
                "payload": payload,
            }
            if config.auto_submit_result:
                result = request_json(
                    session,
                    config,
                    "POST",
                    f"/api/v1/host/inference/{task_id}/result",
                    json_body=payload,
                )
                artifact["submitted_at"] = datetime.now(tz=timezone.utc).isoformat()
                artifact["response"] = result
            else:
                artifact["response"] = {"skipped": True}
            write_json(artifact_path, artifact)
            upsert_jsonl(
                config.inference_result_root / "manifest.jsonl",
                "task_id",
                {
                    "task_id": task_id,
                    "artifact_path": str(artifact_path),
                    "local_audio_path": str(local_audio),
                    "submitted_at": artifact["submitted_at"],
                },
            )
            completed += 1
            log(
                "inference_processed",
                task_id=task_id,
                local_audio=str(local_audio),
                artifact_path=str(artifact_path),
                submitted=config.auto_submit_result,
            )
        except Exception as exc:
            failed += 1
            failure_artifact = {
                "task_id": task_id,
                "audio_url": audio_url,
                "local_audio_path": str(local_audio) if local_audio else None,
                "voice_part": voice_part,
                "failed_at": datetime.now(tz=timezone.utc).isoformat(),
                "error": str(exc),
            }
            try:
                fail_result = request_json(
                    session,
                    config,
                    "POST",
                    f"/api/v1/host/inference/{task_id}/fail",
                    json_body={
                        "host_id": config.host_id,
                        "lease_id": lease_id,
                        "error_message": str(exc),
                    },
                )
                failure_artifact["response"] = fail_result
            except Exception as fail_exc:
                failure_artifact["response"] = {"fail_report_error": str(fail_exc)}
            write_json(artifact_path, failure_artifact)
            log(
                "inference_failed",
                task_id=task_id,
                voice_part=voice_part,
                detail=str(exc),
            )
    write_heartbeat(config, "ok", {"inference_done": completed, "inference_failed": failed})
    return completed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    try:
        if args.once:
            run_once(args.config)
            return 0
        config = load_config(args.config)
        ensure_config_ready(config)
        while True:
            try:
                run_once(args.config)
            except Exception as exc:
                write_heartbeat(config, "error", {"detail": str(exc)})
                log("inference_loop_error", detail=str(exc))
            time.sleep(config.interval_sec)
    except HostMvpError as exc:
        log("inference_fatal", detail=str(exc))
        return 1
    except KeyboardInterrupt:
        log("inference_stopped")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
