from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PAPER = RAW / "paper"
EXEC = RAW / "bfcl_exec"
CACHE = ROOT / "data" / "cache"          # LLM responses, keyed by request hash
RESULTS = ROOT / "results"

BASE_FILE = "BFCL_v3_combined_simple_live_simple"
LIVE_SIMPLE_ROWS = range(400, 658)       # verified: rows 400..657 of the combined file are live_simple, in order
