"""Make a copied ./mlruns folder usable on another machine.

MLflow's file store writes absolute artifact paths into meta.yaml. After moving the
project (e.g. unpacking the zip on a new laptop) run once from the repo root:
    python scripts/fix_mlruns_paths.py
"""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
MLRUNS = ROOT / "mlruns"
pat = re.compile(r"file://(/[^\s\"']*?)/mlruns")
n = 0
for f in MLRUNS.rglob("meta.yaml"):
    s = f.read_text()
    new = pat.sub(lambda m: f"file://{ROOT.as_posix()}/mlruns", s)
    if new != s:
        f.write_text(new)
        n += 1
print(f"rewrote {n} meta.yaml files -> {ROOT}/mlruns")
