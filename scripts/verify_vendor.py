"""Check that vendored BFCL functions match upstream source, by AST (upstream is parsed, never run)."""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "data/raw/bfcl_exec/executable_python_function.py.txt"
VENDORED = ROOT / "src/tooltrust/bfcl_vendor/exec_functions.py"
INTENDED_CHANGES = {"estimate_derivative"}  # eval() replaced by a vetted-AST lambda compiler


def bodies(path: Path) -> dict:
    out = {}
    for n in ast.parse(path.read_text()).body:
        if isinstance(n, ast.FunctionDef):
            body = n.body
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                    and isinstance(body[0].value.value, str):
                body = body[1:]  # docstrings are dropped in the vendored copy
            out[n.name] = ast.dump(ast.Module(body=body, type_ignores=[]), annotate_fields=False) + ast.dump(n.args)
    return out


def main() -> int:
    up, mine = bodies(UPSTREAM), bodies(VENDORED)
    public = [k for k in mine if not k.startswith("_")]
    missing = [k for k in public if k not in up]
    differs = [k for k in public if k in up and up[k] != mine[k] and k not in INTENDED_CHANGES]
    print(f"vendored={len(public)} missing_upstream={missing} unexpected_diffs={differs}")
    return 1 if (missing or differs) else 0


if __name__ == "__main__":
    sys.exit(main())
