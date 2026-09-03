#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
MANIFEST="$REPO_ROOT/tools/.runtime_packages.tsv"

if [[ $# -ne 1 ]]; then
  echo "Usage: bash tools/create_runtime_view.sh OUTPUT_DIRECTORY" >&2
  exit 2
fi

RUNTIME=$1
if [[ -e "$RUNTIME" ]]; then
  echo "Refusing to overwrite existing path: $RUNTIME" >&2
  exit 2
fi

mkdir -p "$RUNTIME"
while IFS=$'\t' read -r package relative_source; do
  [[ -n "$package" ]] || continue
  cp -R "$REPO_ROOT/$relative_source" "$RUNTIME/$package"
done < "$MANIFEST"

ln -s "$REPO_ROOT/data" "$RUNTIME/data"

cat <<EOF
Runtime view created at:
  $RUNTIME

For paper-facing checks, run tools/check_experiment.sh from the repository
root. The runtime view is intended for archived module and PBS commands.
EOF
