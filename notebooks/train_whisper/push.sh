#!/usr/bin/env bash
# Bundle src/normalize.py into the training script and push it to Kaggle.
# Usage: ./push.sh                        full run 1
#        ./push.sh --variant=punct_strip  another variant (see VARIANTS), pushed to its own kernel
#        ./push.sh --smoke                short test run (few steps, 32 test clips)
#        ./push.sh --build                bundle only, don't push (for local testing)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$here/../.."
build="$here/build"
mkdir -p "$build"

variant="run1" smoke="" build_only=""
for arg in "$@"; do
  case "$arg" in
    --variant=*) variant="${arg#--variant=}" ;;
    --smoke) smoke=1 ;;
    --build) build_only=1 ;;
    *) echo "unknown option: $arg"; exit 1 ;;
  esac
done

{
  cat "$root/src/normalize.py"
  echo
  grep -v '^from normalize import' "$here/train_whisper.py"
} > "$build/train_whisper.py"
cp "$here/kernel-metadata.json" "$build/"

sed -i '' "s/^VARIANT = \"run1\"/VARIANT = \"$variant\"/" "$build/train_whisper.py"
if [[ "$variant" != "run1" ]]; then
  slug="khmer-whisper-${variant//_/-}"
  sed -i '' "s/khmer-whisper-run1/$slug/g" "$build/kernel-metadata.json"
fi
[[ -n "$smoke" ]] && sed -i '' 's/^SMOKE_TEST = False/SMOKE_TEST = True/' "$build/train_whisper.py"
[[ -n "$build_only" ]] && { echo "built $build/train_whisper.py ($variant)"; exit 0; }
grep -q '"KAGGLE_USERNAME/' "$build/kernel-metadata.json" && { echo "Set your Kaggle username in kernel-metadata.json first"; exit 1; }

kaggle kernels push -p "$build"
