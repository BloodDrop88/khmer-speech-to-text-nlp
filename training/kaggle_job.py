"""Run our training jobs on Kaggle's GPUs from any computer (Windows, macOS, Linux).

A Kaggle script kernel is a single file, so `push` bundles src/normalize.py + src/data.py + the training
script into one file, writes the kernel settings (2x T4 GPU, internet on, private) and uploads it.
Training runs on Kaggle, not on this computer; this computer only needs Python and the Kaggle CLI.

  python training/kaggle_job.py push whisper                         Whisper run 1 (+ baselines)
  python training/kaggle_job.py push whisper --variant punct_strip   Whisper without punctuation
  python training/kaggle_job.py push whisper --variant long --steps 3000 --finish-by 17:00
                                       run 1 trained longer; sized to finish training by 17:00 local time
  python training/kaggle_job.py push xlsr                            Wav2Vec2-XLSR-53
  python training/kaggle_job.py push whisper_pilots                  3 short Whisper runs (settings check)
  python training/kaggle_job.py push ... --smoke                     short test run (separate kernel)
  python training/kaggle_job.py push ... --build                     bundle only, don't upload

  python training/kaggle_job.py status whisper --variant long        QUEUED / RUNNING / COMPLETE / ERROR
  python training/kaggle_job.py fetch  whisper --variant long        download the outputs (not the ~1 GB
                                       weights) into results/whisper_long/, the Kaggle log as kaggle.log

The Kaggle account is the one the Kaggle CLI is logged in to (`kaggle auth login`); --user overrides it,
e.g. to check or fetch a teammate's kernel that is shared with you.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

JOBS = {
    "whisper": {"script": ROOT / "training/whisper/train_whisper.py"},
    "xlsr": {"script": ROOT / "training/xlsr/train_xlsr.py"},
    # short pilot runs; reuses train_whisper.py's dataset, collator and CER code
    "whisper_pilots": {"script": ROOT / "training/whisper/pilot_whisper.py",
                       "modules": [ROOT / "training/whisper/train_whisper.py"]},
}
WHISPER_VARIANTS = ("run1", "punct_strip", "long")
RESULTS_DIR = {"run1": "whisper", "punct_strip": "whisper_punct_strip", "long": "whisper_long"}
# outputs we don't download: model weights, checkpoints, the dataset copy
SKIP_FILES = r"^(?!.*(safetensors|checkpoint|\.bin$|optimizer|\.pt$|data/)).*"


def kaggle_cmd():
    exe = shutil.which("kaggle")
    return [exe] if exe else [sys.executable, "-m", "kaggle"]


def kaggle(*args, check=True):
    out = subprocess.run(kaggle_cmd() + list(args), capture_output=True, text=True, encoding="utf-8",
                         errors="replace")
    text = (out.stdout + out.stderr).strip()
    if check and out.returncode != 0:
        sys.exit(f"kaggle {' '.join(args)} failed:\n{text}")
    return text


def kaggle_user(args):
    if args.user:
        return args.user
    m = re.search(r"username:\s*(\S+)", kaggle("config", "view", check=False))
    if not m or m.group(1) == "None":
        sys.exit("Not logged in to Kaggle. Run `kaggle auth login` (or pass --user NAME).")
    return m.group(1)


def slug(args):
    if args.model == "xlsr":
        s = "khmer-xlsr53"
    elif args.model == "whisper_pilots":
        s = "khmer-whisper-pilots"
    else:
        s = "khmer-whisper-" + args.variant.replace("_", "-")
    return s + "-smoke" if args.smoke else s


def set_line(code, pattern, new_line):
    """Replace the line matching ^pattern (must exist, so a renamed setting fails loudly)."""
    code, n = re.subn(rf"^{pattern}.*$", new_line, code, count=1, flags=re.M)
    if n != 1:
        sys.exit(f"setting not found in the training script: {pattern}")
    return code


def finish_by_utc(hhmm):
    """'17:00' (this computer's local time, today) -> '2026-11-29T10:00' (UTC), as the script expects."""
    local = datetime.now().astimezone()
    h, m = map(int, hhmm.split(":"))
    target = local.replace(hour=h, minute=m, second=0, microsecond=0)
    if target <= local:
        sys.exit(f"--finish-by {hhmm} is already past (local time now {local:%H:%M})")
    hours = (target - local).total_seconds() / 3600
    print(f"finish training by {target:%H:%M} local time ({hours:.1f} h from now, includes Kaggle's queue)")
    return target.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M")


def bundle(args):
    read = lambda p: p.read_text(encoding="utf-8")

    def drop(text, *prefixes):
        """Remove the import lines starting with these prefixes, including "(...)" continuation lines."""
        out, skipping = [], False
        for line in text.split("\n"):
            if skipping:
                skipping = ")" not in line
            elif line.startswith(prefixes):
                skipping = "(" in line and ")" not in line
            else:
                out.append(line)
        return "\n".join(out)
    script = JOBS[args.model]["script"]
    parts = [read(ROOT / "src/normalize.py"), drop(read(ROOT / "src/data.py"), "from normalize import")]
    for module in JOBS[args.model].get("modules", []):  # bundled as a library: without its main() call
        text, n = re.subn(r'\nif __name__ == "__main__":\n    main\(\)\n', "\n",
                          drop(read(module), "from normalize import", "from data import"))
        if n != 1:
            sys.exit(f"could not remove the main() call from {module.name}")
        parts.append(text)
    imports = ("from normalize import", "from data import") + tuple(
        f"from {m.stem} import" for m in JOBS[args.model].get("modules", []))
    parts.append(drop(read(script), *imports))
    code = "\n".join(parts)
    if args.smoke:
        code = set_line(code, "SMOKE_TEST = ", "SMOKE_TEST = True")
    if args.steps:
        code = set_line(code, "MAX_STEPS = ", f"MAX_STEPS = {args.steps}")
    if args.model == "whisper":
        code = set_line(code, 'VARIANT = "run1"', f'VARIANT = "{args.variant}"')
        if args.finish_by:
            code = set_line(code, 'TRAIN_DEADLINE_UTC = ""', f'TRAIN_DEADLINE_UTC = "{finish_by_utc(args.finish_by)}"')
    for line in code.split("\n"):
        if re.match(r"^(SMOKE_TEST|VARIANT|MAX_STEPS|TRAIN_DEADLINE_UTC|PILOT_STEPS.*) = ", line):
            print("  " + line.split("  #")[0])

    build = script.parent / "build"
    build.mkdir(exist_ok=True)
    (build / script.name).write_text(code, encoding="utf-8", newline="\n")
    meta = {
        "id": f"{args.kaggle_user}/{slug(args)}",
        "title": slug(args),
        "code_file": script.name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",  # 2x T4. (Kaggle's P100 is not supported by its current PyTorch.)
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (build / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return build


def push(args):
    build = bundle(args)
    ref = f"{args.kaggle_user}/{slug(args)}"
    if args.build:
        print(f"built {build} (kernel {ref}); not uploaded")
        return
    print(kaggle("kernels", "push", "-p", str(build)))
    print(f"\npushed: https://www.kaggle.com/code/{ref}")
    print(f"check:  python training/kaggle_job.py status {args.model}"
          + (f" --variant {args.variant}" if args.model == "whisper" else "") + (" --smoke" if args.smoke else ""))


def status(args):
    text = kaggle("kernels", "status", f"{args.kaggle_user}/{slug(args)}", check=False)
    print(text.splitlines()[-1] if text else "(no answer from Kaggle)")
    return text


def fetch(args):
    ref = f"{args.kaggle_user}/{slug(args)}"
    if "COMPLETE" not in status(args):
        sys.exit(f"{ref} has not finished; fetch it when the status is COMPLETE.")
    name = {"xlsr": "xlsr", "whisper_pilots": "whisper_pilots"}.get(args.model) or RESULTS_DIR[args.variant]
    dest = Path(args.dest) if args.dest else ROOT / "results" / (name + ("_smoke" if args.smoke else ""))
    if dest.exists() and any(dest.iterdir()) and not args.overwrite:
        sys.exit(f"{dest} already has files; pass --overwrite to replace them.")
    with tempfile.TemporaryDirectory() as tmp:
        kaggle("kernels", "output", ref, "-p", tmp, "--file-pattern", SKIP_FILES)
        tmp = Path(tmp)
        dest.mkdir(parents=True, exist_ok=True)
        for f in (tmp / "results").glob("*"):
            shutil.copy2(f, dest / f.name)
        for f in (tmp / "model").glob("*"):
            (dest / "model").mkdir(exist_ok=True)
            shutil.copy2(f, dest / "model" / f.name)
        for f in tmp.glob("*.log"):
            shutil.copy2(f, dest / "kaggle.log")
    print(f"downloaded into {dest}:")
    for f in sorted(dest.rglob("*")):
        if f.is_file():
            print(f"  {f.relative_to(dest)}  ({f.stat().st_size / 1e6:.2f} MB)")
    summary = dest / "cer_summary.csv"
    if summary.exists():
        print("\n" + summary.read_text(encoding="utf-8"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["push", "status", "fetch"])
    p.add_argument("model", choices=list(JOBS))
    p.add_argument("--variant", default="run1", choices=WHISPER_VARIANTS, help="Whisper only")
    p.add_argument("--steps", type=int, help="override MAX_STEPS")
    p.add_argument("--finish-by", help="Whisper only: HH:MM local time by which training must end")
    p.add_argument("--smoke", action="store_true", help="short test run, in its own kernel")
    p.add_argument("--build", action="store_true", help="push: bundle only, don't upload")
    p.add_argument("--user", help="Kaggle username (default: the logged-in account)")
    p.add_argument("--dest", help="fetch: folder to download into (default: results/<run>/)")
    p.add_argument("--overwrite", action="store_true", help="fetch: replace files already in the folder")
    args = p.parse_args()
    if args.model != "whisper" and (args.variant != "run1" or args.finish_by):
        p.error("--variant and --finish-by are for whisper only")
    args.kaggle_user = kaggle_user(args)
    {"push": push, "status": status, "fetch": fetch}[args.action](args)


if __name__ == "__main__":
    main()
