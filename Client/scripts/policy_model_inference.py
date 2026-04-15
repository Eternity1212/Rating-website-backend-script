from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from host_mvp_common import HostMvpError, SKILLS, _load_model_shape_config, normalize_voice_part


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run policy-model inference for one audio file")
    parser.add_argument("--audio-path", required=True)
    parser.add_argument("--voice-part", required=True)
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--model-config-path", default=None)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def extract_policy_mfcc(audio_path: Path):
    import librosa
    import numpy as np

    audio, _ = librosa.load(str(audio_path), sr=None, res_type="kaiser_fast")
    audio = librosa.util.normalize(audio)
    # Match the MFCC definition used by the existing SFT/DPO pipeline.
    mfcc = librosa.feature.mfcc(y=audio, sr=16000, n_mfcc=40)

    max_pad_len = 128
    pad_width = max_pad_len - mfcc.shape[1]
    if pad_width < 0:
        mfcc = mfcc[:, :max_pad_len]
    else:
        mfcc = np.pad(mfcc, pad_width=((0, 0), (0, pad_width)), mode="constant")
    return mfcc


def load_state_dict(checkpoint_path: Path, device):
    import torch

    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    if not isinstance(state_dict, dict):
        raise HostMvpError(f"不支持的 checkpoint 格式: {checkpoint_path}")

    return {
        key[7:] if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }


def validate_scores(scores: dict[str, int]) -> dict[str, int]:
    result = {}
    for skill in SKILLS:
        if skill not in scores:
            raise HostMvpError(f"推理结果缺少字段: {skill}")
        score = int(scores[skill])
        if score < 1 or score > 5:
            raise HostMvpError(f"推理结果超出 1-5 范围: {skill}={score}")
        result[skill] = score
    return result


def run_inference(
    *,
    audio_path: Path,
    voice_part: str,
    checkpoint_path: Path,
    model_config_path: Path | None,
    device_name: str,
) -> dict[str, object]:
    import torch
    from dpo.model_dpo import build_model

    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)

    model_shape = _load_model_shape_config(model_config_path)
    model = build_model(model_shape, device)
    model.load_state_dict(load_state_dict(checkpoint_path, device))
    model.eval()

    mfcc = extract_policy_mfcc(audio_path)
    mfcc_tensor = torch.tensor(mfcc, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        logits, _, _ = model(mfcc_tensor)

    if logits.ndim != 2 or logits.shape[0] != 1 or logits.shape[1] != 50:
        raise HostMvpError(f"policy model 输出形状异常: {tuple(logits.shape)}，期望 (1, 50)")

    predictions = logits.view(logits.shape[0], 5, 10).argmax(dim=1).squeeze(0).cpu().tolist()
    scores = {skill: int(predictions[index]) + 1 for index, skill in enumerate(SKILLS)}

    return {
        "scores": validate_scores(scores),
        "resolved_voice_part": normalize_voice_part(voice_part),
        "checkpoint_path": str(checkpoint_path.resolve()),
    }


def main() -> int:
    args = parse_args()
    audio_path = Path(args.audio_path).expanduser().resolve()
    checkpoint_path = Path(args.checkpoint_path).expanduser().resolve()
    model_config_path = Path(args.model_config_path).expanduser().resolve() if args.model_config_path else None

    try:
        if not audio_path.exists():
            raise HostMvpError(f"音频文件不存在: {audio_path}")
        if not checkpoint_path.exists():
            raise HostMvpError(f"checkpoint 不存在: {checkpoint_path}")

        payload = run_inference(
            audio_path=audio_path,
            voice_part=args.voice_part,
            checkpoint_path=checkpoint_path,
            model_config_path=model_config_path,
            device_name=args.device,
        )
        print(json.dumps(payload, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
