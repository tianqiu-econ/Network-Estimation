#!/usr/bin/env bash
# Run every example; outputs go to examples/output/. Stops at the first failed check.
set -euo pipefail
cd "$(dirname "$0")"
for f in ex0*.py; do
  echo "== $f"
  python3 "$f"
done
echo "all examples passed"
