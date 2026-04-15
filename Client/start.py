"""
统一启动入口。

- 默认启动当前 MVP 轮询脚本
- 使用 --legacy 时启动旧版 src/main.py
"""

from __future__ import annotations

import argparse
import asyncio
import subprocess
import sys
import time
from pathlib import Path


CLIENT_ROOT = Path(__file__).resolve().parent
SRC_DIR = CLIENT_ROOT / "src"
SCRIPTS_DIR = CLIENT_ROOT / "scripts"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="统一启动入口")
    parser.add_argument(
        "--mode",
        choices=("all", "inference", "feedback"),
        default="all",
        help="MVP 模式下要启动的组件，默认同时启动 inference 和 feedback",
    )
    parser.add_argument("--config", default=None, help="MVP 脚本配置文件路径")
    parser.add_argument("--once", action="store_true", help="MVP 脚本只执行一轮后退出")
    parser.add_argument("--dry-run", action="store_true", help="只打印将执行的命令，不真正启动")
    parser.add_argument("--legacy", action="store_true", help="启动旧版 src/main.py")
    parser.add_argument(
        "--skip-update",
        action="store_true",
        help="legacy 模式下跳过更新检查",
    )
    return parser.parse_args()


def build_mvp_commands(args: argparse.Namespace) -> list[tuple[str, list[str]]]:
    resolved_config = None
    if args.config:
        resolved_config = str(Path(args.config).expanduser().resolve())

    selected = []
    if args.mode in {"all", "inference"}:
        cmd = [sys.executable, str(SCRIPTS_DIR / "host_mvp_inference.py")]
        if resolved_config:
            cmd.extend(["--config", resolved_config])
        if args.once:
            cmd.append("--once")
        selected.append(("inference", cmd))

    if args.mode in {"all", "feedback"}:
        cmd = [sys.executable, str(SCRIPTS_DIR / "host_mvp_feedback.py")]
        if resolved_config:
            cmd.extend(["--config", resolved_config])
        if args.once:
            cmd.append("--once")
        selected.append(("feedback", cmd))

    return selected


def print_commands(commands: list[tuple[str, list[str]]]) -> None:
    for name, cmd in commands:
        print(f"[{name}] {' '.join(cmd)}")


def run_mvp_once(commands: list[tuple[str, list[str]]], dry_run: bool) -> int:
    print("启动模式: MVP 单轮执行")
    print_commands(commands)
    if dry_run:
        return 0

    exit_code = 0
    for name, cmd in commands:
        print(f"开始执行 {name}...")
        result = subprocess.run(cmd, cwd=str(CLIENT_ROOT))
        if result.returncode != 0:
            print(f"{name} 执行失败，退出码: {result.returncode}")
            exit_code = result.returncode
            break
    return exit_code


def stop_processes(processes: list[tuple[str, subprocess.Popen]]) -> None:
    for _, process in processes:
        if process.poll() is None:
            process.terminate()

    deadline = time.time() + 5
    for _, process in processes:
        if process.poll() is not None:
            continue
        timeout = max(0.1, deadline - time.time())
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def run_mvp_loop(commands: list[tuple[str, list[str]]], dry_run: bool) -> int:
    print("启动模式: MVP 常驻轮询")
    print_commands(commands)
    if dry_run:
        return 0

    processes: list[tuple[str, subprocess.Popen]] = []
    try:
        for name, cmd in commands:
            print(f"拉起 {name} 进程...")
            process = subprocess.Popen(cmd, cwd=str(CLIENT_ROOT))
            processes.append((name, process))

        while True:
            for name, process in processes:
                return_code = process.poll()
                if return_code is not None:
                    print(f"{name} 已退出，退出码: {return_code}")
                    stop_processes(processes)
                    return return_code
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("收到中断信号，正在停止所有 MVP 进程...")
        stop_processes(processes)
        return 0


def check_and_update_on_startup() -> bool:
    try:
        from config.update import UpdateManager

        print("正在检查更新...")
        updater = UpdateManager()
        update_info = updater.check_for_updates()

        if not update_info:
            print("当前已是最新版本")
            return True

        print(f"发现新版本: {update_info['version']}")
        print(f"更新内容: {update_info['update_content']}")
        while True:
            choice = input("是否现在更新? (y/n): ").lower().strip()
            if choice in ["y", "yes", "是"]:
                print("开始更新...")
                success = updater.perform_update()
                if success:
                    print("更新完成，请重新启动程序")
                    return False
                print("更新失败，继续使用当前版本")
                return True
            if choice in ["n", "no", "否"]:
                print("跳过更新，继续启动")
                return True
            print("请输入 y 或 n")
    except Exception as exc:
        print(f"检查更新时发生错误: {exc}")
        print("跳过更新检查，继续启动")
        return True


def run_legacy(skip_update: bool, dry_run: bool) -> int:
    print("启动模式: legacy src/main.py")
    if dry_run:
        print(f"[legacy] {sys.executable} {SRC_DIR / 'main.py'}")
        return 0

    if not skip_update and not check_and_update_on_startup():
        print("程序需要重启以应用更新")
        return 0

    if not SRC_DIR.exists() or not any(SRC_DIR.iterdir()):
        print("src 目录为空或不存在，请先更新程序")
        return 1

    sys.path.insert(0, str(CLIENT_ROOT))
    sys.path.insert(0, str(SRC_DIR))

    try:
        import main

        print("启动旧版模型评分客户端...")
        asyncio.run(main.main())
        return 0
    except ImportError as exc:
        print(f"导入主程序模块失败: {exc}")
        return 1
    except Exception as exc:
        print(f"运行主程序时发生错误: {exc}")
        return 1


def main() -> int:
    args = parse_args()
    print("客户端启动中...")

    if args.legacy:
        return run_legacy(skip_update=args.skip_update, dry_run=args.dry_run)

    commands = build_mvp_commands(args)
    if args.once:
        return run_mvp_once(commands, dry_run=args.dry_run)
    return run_mvp_loop(commands, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
