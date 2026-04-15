from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None


REPO_ROOT = Path(__file__).resolve().parents[2]
INFERENCE_ROOT = REPO_ROOT / "outputs" / "host_mvp" / "inference"
FEEDBACK_ROOT = REPO_ROOT / "outputs" / "feedback"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect one Host MVP task end-to-end")
    parser.add_argument("--task-id", default=None, help="Task ID to inspect")
    parser.add_argument("--feedback-id", default=None, help="Feedback ID to inspect")
    parser.add_argument("--timezone", default="Asia/Shanghai", help="Timezone used for local-time display")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def format_dt(value: str | None, tz_name: str) -> str:
    dt = parse_iso(value)
    if dt is None:
        return str(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    if ZoneInfo is not None:
        try:
            local_tz = ZoneInfo(tz_name)
        except Exception:
            local_tz = datetime.now().astimezone().tzinfo
    else:
        local_tz = datetime.now().astimezone().tzinfo

    local_dt = dt.astimezone(local_tz)
    return f"{value} | {local_dt.strftime('%Y-%m-%d %H:%M:%S %Z')}"


def find_inference_artifacts(task_id: str) -> list[Path]:
    return sorted(INFERENCE_ROOT.rglob(f"{task_id}/result_payload.json"))


def find_feedback_artifacts(*, task_id: str | None = None, feedback_id: str | None = None) -> list[Path]:
    artifacts: list[Path] = []
    for path in sorted(FEEDBACK_ROOT.rglob("*.json")):
        if path.name == "manifest.jsonl":
            continue
        try:
            payload = load_json(path)
        except Exception:
            continue
        if feedback_id and payload.get("feedback_id") == feedback_id:
            artifacts.append(path)
        elif task_id and payload.get("task_id") == task_id:
            artifacts.append(path)
    return artifacts


def classify_inference(payload: dict[str, Any]) -> tuple[str, list[str]]:
    warnings: list[str] = []
    score_payload = payload.get("payload", {})
    scores = score_payload.get("scores", {})
    model_version = str(score_payload.get("model_version", ""))
    score_values = [value for value in scores.values() if isinstance(value, int)]

    if any(value < 1 or value > 5 for value in score_values):
        warnings.append("scores contain values outside 1-5")
    if model_version.startswith("m1-mock-local"):
        return "mock", warnings
    if "policy" in model_version:
        return "policy", warnings
    return "unknown", warnings


def compare_scores(left: dict[str, Any] | None, right: dict[str, Any] | None) -> tuple[bool | None, list[str]]:
    if left is None or right is None:
        return None, []
    mismatches = []
    keys = sorted(set(left) | set(right))
    for key in keys:
        if left.get(key) != right.get(key):
            mismatches.append(f"{key}: {left.get(key)} != {right.get(key)}")
    return len(mismatches) == 0, mismatches


def print_section(title: str) -> None:
    print()
    print(title)
    print("-" * len(title))


def print_kv(label: str, value: Any) -> None:
    print(f"{label}: {value}")


def inspect(task_id: str, feedback_id: str | None, tz_name: str) -> int:
    inference_paths = find_inference_artifacts(task_id)
    feedback_paths = find_feedback_artifacts(task_id=task_id)
    if feedback_id:
        feedback_paths = [path for path in feedback_paths if load_json(path).get("feedback_id") == feedback_id]

    print_section("Summary")
    print_kv("task_id", task_id)
    print_kv("feedback_filter", feedback_id or "-")
    print_kv("inference_artifacts", len(inference_paths))
    print_kv("feedback_artifacts", len(feedback_paths))

    inference_payload = load_json(inference_paths[-1]) if inference_paths else None
    feedback_payloads = [load_json(path) for path in feedback_paths]

    if inference_payload is not None:
        score_payload = inference_payload.get("payload", {})
        inference_kind, warnings = classify_inference(inference_payload)
        print_section("Inference")
        print_kv("artifact_path", inference_paths[-1])
        print_kv("submitted_at", format_dt(inference_payload.get("submitted_at"), tz_name))
        print_kv("audio_url", inference_payload.get("audio_url"))
        print_kv("local_audio_path", inference_payload.get("local_audio_path"))
        print_kv("voice_part", inference_payload.get("voice_part"))
        print_kv("resolved_voice_part", inference_payload.get("resolved_voice_part"))
        print_kv("checkpoint_path", inference_payload.get("checkpoint_path"))
        print_kv("model_version", score_payload.get("model_version"))
        print_kv("scorer_kind", inference_kind)
        print_kv("scores", json.dumps(score_payload.get("scores", {}), ensure_ascii=False))
        if warnings:
            print_kv("warnings", "; ".join(warnings))
    else:
        print_section("Inference")
        print("No local inference artifact found for this task_id.")

    if feedback_payloads:
        print_section("Feedback")
        for index, payload in enumerate(feedback_payloads, start=1):
            print_kv("feedback_artifact", feedback_paths[index - 1])
            print_kv("feedback_id", payload.get("feedback_id"))
            print_kv("created_at", format_dt(payload.get("created_at"), tz_name))
            print_kv("pulled_at", format_dt(payload.get("pulled_at"), tz_name))
            print_kv("original_scores", json.dumps(payload.get("original_scores", {}), ensure_ascii=False))
            print_kv("corrected_scores", json.dumps(payload.get("corrected_scores", {}), ensure_ascii=False))
            print_kv("delta", json.dumps(payload.get("delta", {}), ensure_ascii=False))
            print_kv("acked", payload.get("acked"))
            print_kv("train_job_id", payload.get("train_job_id"))
            if index != len(feedback_payloads):
                print()
    else:
        print_section("Feedback")
        print("No local feedback artifact found for this task_id.")

    print_section("Checks")
    if inference_payload is not None:
        inference_scores = inference_payload.get("payload", {}).get("scores", {})
        all_in_range = all(isinstance(value, int) and 1 <= value <= 5 for value in inference_scores.values())
        print_kv("inference_scores_in_1_5", all_in_range)
        print_kv("has_checkpoint_path", bool(inference_payload.get("checkpoint_path")))
    else:
        inference_scores = None

    if feedback_payloads:
        for payload in feedback_payloads:
            matched, mismatches = compare_scores(inference_scores, payload.get("original_scores"))
            label = f"feedback_original_matches_inference[{payload.get('feedback_id')}]"
            print_kv(label, matched if matched is not None else "unknown")
            if mismatches:
                print_kv(f"mismatches[{payload.get('feedback_id')}]", "; ".join(mismatches))
    else:
        print_kv("feedback_present", False)

    return 0


def main() -> int:
    args = parse_args()
    if not args.task_id and not args.feedback_id:
        raise SystemExit("Provide --task-id or --feedback-id")

    task_id = args.task_id
    feedback_id = args.feedback_id
    if feedback_id and not task_id:
        feedback_paths = find_feedback_artifacts(feedback_id=feedback_id)
        if not feedback_paths:
            raise SystemExit(f"Feedback not found: {feedback_id}")
        feedback_payload = load_json(feedback_paths[-1])
        task_id = str(feedback_payload["task_id"])

    if task_id is None:
        raise SystemExit("Unable to resolve task_id")

    return inspect(task_id=task_id, feedback_id=feedback_id, tz_name=args.timezone)


if __name__ == "__main__":
    raise SystemExit(main())
