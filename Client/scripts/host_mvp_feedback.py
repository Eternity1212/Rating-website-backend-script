from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from host_mvp_common import (
    HostMvpError,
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


def _feedback_folder_from_created_at(created_at_raw: str) -> str:
    try:
        created_at = datetime.fromisoformat(created_at_raw.replace("Z", "+00:00"))
    except ValueError:
        created_at = datetime.now(tz=timezone.utc)
    return created_at.astimezone(timezone.utc).strftime("%Y/%m/%d")


def _build_feedback_artifact_path(base_root: Path, feedback_id: str, created_at_raw: str) -> Path:
    dated_root = base_root / _feedback_folder_from_created_at(created_at_raw)
    dated_root.mkdir(parents=True, exist_ok=True)
    return dated_root / f"{feedback_id}.json"


def _canonical_feedback_root(config_path: Path) -> Path:
    return config_path.parents[2] / "outputs" / "feedback"


def _resolve_feedback_destinations(config_path: Path, feedback_root: Path, feedback_manifest: Path) -> tuple[Path, Path, list[tuple[Path, Path]]]:
    canonical_root = _canonical_feedback_root(config_path)
    canonical_manifest = canonical_root / "manifest.jsonl"
    legacy_root = (config_path.parents[2] / "outputs" / "host_mvp" / "feedback").resolve()
    resolved_feedback_root = feedback_root.resolve()
    resolved_feedback_manifest = feedback_manifest.resolve()
    if resolved_feedback_root == legacy_root:
        return canonical_root, canonical_manifest, [(resolved_feedback_root, resolved_feedback_manifest)]
    return resolved_feedback_root, resolved_feedback_manifest, []


def run_once(config_path: str | None = None) -> int:
    config = load_config(config_path)
    ensure_config_ready(config)
    feedback_root, feedback_manifest, mirror_destinations = _resolve_feedback_destinations(
        config.config_path,
        config.feedback_root,
        config.feedback_manifest,
    )
    feedback_root.mkdir(parents=True, exist_ok=True)
    feedback_manifest.parent.mkdir(parents=True, exist_ok=True)
    for mirror_root, mirror_manifest in mirror_destinations:
        mirror_root.mkdir(parents=True, exist_ok=True)
        mirror_manifest.parent.mkdir(parents=True, exist_ok=True)
    session = create_session()
    response = request_json(
        session,
        config,
        "POST",
        "/api/v1/host/feedback/poll",
        json_body={
            "host_id": config.host_id,
            "max_items": config.max_items,
            "include_acked": config.include_acked_feedback,
        },
    )
    items = response.get("items", [])
    if not items:
        log("feedback_no_items", host_id=config.host_id, feedback_root=str(feedback_root))
        write_heartbeat(config, "idle", {"feedback_done": 0})
        return 0

    completed = 0
    audio_cache_root = feedback_root / "audio_cache"
    for item in items:
        feedback_id = str(item["feedback_id"])
        local_audio_path = None
        if config.download_feedback_audio:
            local_audio_path = str(
                download_audio(
                    session,
                    config,
                    task_key=f"feedback_{feedback_id}",
                    audio_url=str(item["audio_url"]),
                    target_root=audio_cache_root,
                )
            )
        artifact = {
            "feedback_id": feedback_id,
            "task_id": str(item["task_id"]),
            "audio_url": str(item["audio_url"]),
            "local_audio_path": local_audio_path,
            "original_scores": item["original_scores"],
            "corrected_scores": item["corrected_scores"],
            "delta": item["delta"],
            "created_at": item["created_at"],
            "pulled_at": datetime.now(tz=timezone.utc).isoformat(),
            "acked": False,
            "train_job_id": None,
            "ack_response": None,
        }
        if config.auto_ack_feedback:
            train_job_id = f"train_{uuid4().hex[:10]}"
            try:
                result = request_json(
                    session,
                    config,
                    "POST",
                    f"/api/v1/host/feedback/{feedback_id}/ack",
                    json_body={"host_id": config.host_id, "train_job_id": train_job_id},
                )
                artifact["acked"] = True
                artifact["train_job_id"] = train_job_id
                artifact["ack_response"] = result
            except Exception as exc:
                artifact["ack_response"] = {"ok": False, "detail": str(exc)}
                log("feedback_ack_failed", feedback_id=feedback_id, detail=str(exc))
        else:
            artifact["ack_response"] = {"skipped": True}
        artifact_path = _build_feedback_artifact_path(
            feedback_root, feedback_id, str(artifact["created_at"])
        )
        write_json(artifact_path, artifact)
        upsert_jsonl(
            feedback_manifest,
            "feedback_id",
            {
                "feedback_id": feedback_id,
                "task_id": artifact["task_id"],
                "artifact_path": str(artifact_path),
                "local_audio_path": local_audio_path,
                "acked": artifact["acked"],
                "train_job_id": artifact["train_job_id"],
            },
        )
        for mirror_root, mirror_manifest in mirror_destinations:
            mirror_artifact_path = _build_feedback_artifact_path(
                mirror_root, feedback_id, str(artifact["created_at"])
            )
            write_json(mirror_artifact_path, artifact)
            upsert_jsonl(
                mirror_manifest,
                "feedback_id",
                {
                    "feedback_id": feedback_id,
                    "task_id": artifact["task_id"],
                    "artifact_path": str(mirror_artifact_path),
                    "local_audio_path": local_audio_path,
                    "acked": artifact["acked"],
                    "train_job_id": artifact["train_job_id"],
                },
            )
        completed += 1
        log(
            "feedback_processed",
            feedback_id=feedback_id,
            artifact_path=str(artifact_path),
            acked=artifact["acked"],
        )
    write_heartbeat(config, "ok", {"feedback_done": completed})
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
                log("feedback_loop_error", detail=str(exc))
            time.sleep(config.interval_sec)
    except HostMvpError as exc:
        log("feedback_fatal", detail=str(exc))
        return 1
    except KeyboardInterrupt:
        log("feedback_stopped")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
