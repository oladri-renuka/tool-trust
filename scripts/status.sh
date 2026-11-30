#!/usr/bin/env bash
# One-screen status of the background LLM runs. Usage: bash scripts/status.sh   (or: watch -n 30 bash scripts/status.sh)
cd "$(dirname "$0")/.."
echo "== driver ($(pgrep -f run_groq.sh >/dev/null && echo running || echo NOT running))"
tail -3 results/logs/driver.log 2>/dev/null | sed 's/^/  /'
echo "== latest progress line per run"
for f in results/logs/exec_gpt-oss-20b.log results/logs/repro_openai_gpt-oss-20b.log \
         results/logs/repro_openai_gpt-oss-120b.log results/logs/exec_gpt-oss-120b.log \
         results/logs/repro_qwen_qwen3.8-27b.log; do
  name=$(basename "$f" .log)
  if [ -f "results/logs/$name.done" ]; then echo "  $name: COMPLETE"; continue; fi
  line=$(grep -E '^\[[0-9:]+\]   (repro|exec decisions)' "$f" 2>/dev/null | tail -1 | cut -c1-150)
  echo "  $name: ${line:-not started}"
done
echo "== responses cached per model"
find data/cache -name '*.json' -path '*/*/*/*' | sed 's|data/cache/||; s|/.*||' | sort | uniq -c | sed 's/^/  /'
python3 -c "from tooltrust.llm import SpendGuard as S; g=S(); print(f'== OpenRouter spend: \${g.total():.4f} of \${g.max_usd:.2f} cap')"
echo "== defense experiments"
for e in e2 e3 e4; do
  last=$(grep -E '^\[[0-9:]+\]   e[234]_|rows ->|Traceback' results/logs/$e.log 2>/dev/null | tail -1 | cut -c1-140)
  echo "  $e: ${last:-not started}"
done
