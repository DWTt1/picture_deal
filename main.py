import argparse
import json
from pathlib import Path
import subprocess
import sys

COMMANDS = {
    "check": "检查依赖、硬件和本地 OCR 推理",
    "scan": "递归统计图像格式与显示分辨率",
    "detect": "检测叠加信息并保存掩膜及检测结果",
    "retry-failed": "重新检测 SQLite 中曾失败且仍在输入目录中的图像",
    "clean": "按已有检测结果自动修复",
}


def main(argv=None):
    from core.config import ROOT, load_settings

    parser = argparse.ArgumentParser(
        description="本地一键生成修复图、掩膜和预览。传入输入和输出目录，或不加参数使用配置文件。",
        epilog="分阶段命令 " + "；".join(f"{cmd} {description}" for cmd, description in COMMANDS.items()),
    )
    parser.add_argument("paths", nargs="*", metavar="目录或命令", help="输入目录 输出目录，或分阶段命令")
    parser.add_argument("--config", default=ROOT / "config.yaml", help="YAML 配置文件路径")
    parser.add_argument("--input", help="覆盖输入目录")
    parser.add_argument("--run-dir", help="隔离本轮的 output、reports、state 和 logs")
    parser.add_argument("--limit", type=int, help="最多尝试处理的图片数，续跑时不计入跳过项")
    parser.add_argument("--backend", choices=("hybrid", "opencv", "lama"),
                        help="为本轮 clean 覆盖修复模式")
    parser.add_argument("--enable-lama", action="store_true",
                        help="允许本轮 clean 使用已安装的本地 LaMa")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", dest="resume", action="store_true", help="跳过已有产物")
    mode.add_argument("--no-resume", dest="resume", action="store_false", help="重新处理并覆盖同名产物")
    parser.set_defaults(resume=None)
    args = parser.parse_intermixed_args(argv)
    command, input_dir, output_dir = None, args.input, None
    if len(args.paths) == 1 and args.paths[0] in COMMANDS:
        command = args.paths[0]
    elif len(args.paths) == 2 and not args.input:
        input_dir, output_dir = args.paths
    elif args.paths:
        parser.error('请使用 python main.py "输入目录" "输出目录" 或指定一个分阶段命令')
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须为正整数")
    if command is None and args.run_dir:
        parser.error("--run-dir 用于分阶段命令，直接修复请传入输出目录")
    if command != "clean" and (args.backend or args.enable_lama):
        parser.error("--backend 和 --enable-lama 仅用于 clean")
    try:
        settings = load_settings(args.config, input_dir, args.run_dir,
                                 direct=command is None, output_dir=output_dir)
        if command is None:
            from core.direct_repair import repair_batch

            result = repair_batch(settings, args.limit, resume=args.resume, progress=True)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return int(bool(result.get("failed")))
        if command == "check":
            from scripts.environment_check import check
            result, okay = check(settings)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if okay else 1
        from core.task_manager import detect_batch, scan
        from core.logger import configure_logging

        configure_logging(settings.logs)
        if command == "clean":
            from core.repair_tasks import clean_batch
            if args.backend:
                settings["inpaint"]["mode"] = args.backend
            if args.enable_lama:
                settings["inpaint"]["lama_enabled"] = True
            result = clean_batch(settings, args.limit, args.resume)
        elif command == "scan":
            result = scan(settings)
        else:
            result = detect_batch(settings, args.limit, args.resume,
                                  retry=command == "retry-failed")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return int(bool(result.get("failed")))
    except KeyboardInterrupt:
        message = ("已中断。已写出的图片保存在输出目录。" if command is None
                   else "已中断。已提交的检测和修复任务保存在 SQLite。")
        print(message, file=sys.stderr)
        return 130
    except Exception as error:
        print(f"执行失败：{type(error).__name__}: {error}", file=sys.stderr)
        return 1


def cli():
    script = Path(__file__).resolve()
    environment = script.parent / ".venv"
    executable = environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if executable.is_file() and Path(sys.prefix).resolve() != environment.resolve():
        # The host's system interpreter may not support the installed PaddleOCR.
        try:
            return subprocess.call([str(executable), "-X", "utf8", str(script), *sys.argv[1:]])
        except KeyboardInterrupt:
            return 130
    return main()


if __name__ == "__main__":
    raise SystemExit(cli())
