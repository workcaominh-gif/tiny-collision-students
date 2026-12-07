"""Status table of the v2 variants.  python fastvit_v2_status.py OUT_DIR | --best OUT_DIR | --flags NAME (reads OUT/NAME/flags.txt; set V2_OUT)."""
import json, os, sys
from pathlib import Path

def rows(o):
    out = []
    for d in sorted(Path(o).iterdir()):
        f = d / "val_history.jsonl"
        if not f.exists():
            continue
        h = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        if h:
            out.append((d.name, h[-1]["minutes"], max(x["val"] for x in h if x["val"] is not None), h[-1]["val"], (d / "v2_best.json").exists()))
    return out

if sys.argv[1] == "--best":
    r = [x for x in rows(sys.argv[2]) if not x[0].startswith("r")]
    print(max(r, key=lambda x: x[2])[0])
elif sys.argv[1] == "--flags":
    print(Path(os.environ.get("V2_OUT", "work/out/v2"), sys.argv[2], "flags.txt").read_text().strip())
else:
    print(f"{'variant':14s} {'minutes':>8s} {'best val':>9s} {'last val':>9s} done")
    for n, m, b, l, d in rows(sys.argv[1]):
        print(f"{n:14s} {m:8.1f} {b:9.4f} {l:9.4f} {'yes' if d else ''}")
