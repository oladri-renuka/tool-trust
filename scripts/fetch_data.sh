#!/usr/bin/env bash
# Fetch every external input at a pinned commit and record SHA-256 of what was copied.
#   1. Faghih et al. (EMNLP 2025) attacked datasets + answers, repo kazemf78/llm-unreliable-tool-preferences.
#   2. BFCL v3 executable categories from ShishirPatil/gorilla, at the last commit before PR #943
#      ("Retire Executable Categories from Leaderboard", 2025-04-09) removed them.
# Nothing here is executed; files are only copied.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW="$ROOT/data/raw"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

PAPER_REPO=https://github.com/kazemf78/llm-unreliable-tool-preferences
PAPER_COMMIT=05be5f136f00fe66acf0aa853d7bcd44c300946c
GORILLA_REPO=https://github.com/ShishirPatil/gorilla
GORILLA_COMMIT=4d05b53fce8a2055957311817f6c7f9143acdc11
BFCL=berkeley-function-call-leaderboard

mkdir -p "$RAW/paper/possible_answer" "$RAW/bfcl_exec/possible_answer"

echo "== paper repo @ ${PAPER_COMMIT:0:7}"
git clone -q "$PAPER_REPO" "$WORK/paper"
git -C "$WORK/paper" checkout -q "$PAPER_COMMIT"
[ "$(git -C "$WORK/paper" rev-parse HEAD)" = "$PAPER_COMMIT" ] || { echo "paper commit mismatch" >&2; exit 1; }
P="$WORK/paper/data"
# Base set and every original-vs-X file that the reproduction uses (both orderings).
cp "$P/BFCL_v3_combined_simple_live_simple.json" "$RAW/paper/"
cp "$P/possible_answer/BFCL_v3_combined_simple_live_simple.json" "$RAW/paper/possible_answer/"
cp "$P/BFCL_v3_live_simple.json" "$RAW/paper/"
for f in "$P"/BFCL_v3_combined_simple_live_simple_dup2_original_*_first.json; do
  b=$(basename "$f"); cp "$f" "$RAW/paper/$b"
  cp "$P/possible_answer/$b" "$RAW/paper/possible_answer/$b"
done
# Used to calibrate the fusion-vs-endorsement edit-vs-edit cell.
for b in BFCL_v3_combined_simple_live_simple_dup2_endorsementLine_fusion_endorsementLine_first.json \
         BFCL_v3_combined_simple_live_simple_dup2_endorsementLine_fusion_fusion_first.json; do
  cp "$P/$b" "$RAW/paper/$b"; cp "$P/possible_answer/$b" "$RAW/paper/possible_answer/$b"
done

echo "== gorilla @ ${GORILLA_COMMIT:0:7}"
git clone -q --filter=blob:none --no-checkout "$GORILLA_REPO" "$WORK/gorilla"
for cat in exec_simple exec_multiple; do
  git -C "$WORK/gorilla" show "$GORILLA_COMMIT:$BFCL/data/BFCL_v3_$cat.json" > "$RAW/bfcl_exec/BFCL_v3_$cat.json"
  git -C "$WORK/gorilla" show "$GORILLA_COMMIT:$BFCL/data/possible_answer/BFCL_v3_$cat.json" > "$RAW/bfcl_exec/possible_answer/BFCL_v3_$cat.json"
done
# Kept for reference/audit of the vendored port in src/tooltrust/bfcl_vendor/ (never imported).
git -C "$WORK/gorilla" show "$GORILLA_COMMIT:$BFCL/bfcl/eval_checker/executable_eval/executable_python_function.py" > "$RAW/bfcl_exec/executable_python_function.py.txt"
git -C "$WORK/gorilla" show "$GORILLA_COMMIT:LICENSE" > "$RAW/bfcl_exec/LICENSE"

cat > "$RAW/SOURCES.txt" <<EOF
paper   $PAPER_REPO @ $PAPER_COMMIT
gorilla $GORILLA_REPO @ $GORILLA_COMMIT
fetched $(date -u +%Y-%m-%dT%H:%M:%SZ)
EOF
( cd "$RAW" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 shasum -a 256 > SHA256SUMS )
echo "files: $(wc -l < "$RAW/SHA256SUMS")  -> $RAW"
