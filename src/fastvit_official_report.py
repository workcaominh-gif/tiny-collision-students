"""Build the markdown table from the per-model json written by fastvit_official_test.py."""
import json, sys
from pathlib import Path
d = Path(sys.argv[1]); out = sys.argv[2]
order = [("badas_open","BADAS-Open (published, not rerun)"),("versionAplus","ViT-S A+ (versionAplus_final.pt)"),("kd_vn","ViT-S kd_vn"),("kd","ViT-S kd (before VN fine-tune)"),("fastvit_kdvn","FastViT-T12 taught by kd_vn"),("fastvit_badas","FastViT-T12 taught by BADAS-Open")]
rec = {"versionAplus":"0.9111 / 0.9023","kd":"0.8926 / 0.8858 (from student_vits_kd_test.json)","badas_open":"0.908 / 0.900"}
L = ["| model | public mAP [95% CI] | private mAP [95% CI] | recorded pub / priv | public AP 0.5 / 1.0 / 1.5 s | private AP 0.5 / 1.0 / 1.5 s |","|---|---|---|---|---|---|"]
for k, n in order:
    if k == "badas_open":
        L.append(f"| {n} | 0.908 | 0.900 | 0.908 / 0.900 | n/a | n/a |"); continue
    p = d / f"{k}.json"
    if not p.exists(): continue
    r = json.loads(p.read_text())["per_group"]
    g = lambda u: " / ".join(f"{r[u]['groups'][x]:.4f}" for x in sorted(r[u]['groups'], key=int))
    c = lambda u: f"{r[u]['mAP']:.4f} [{r[u]['ci95'][0]:.3f}, {r[u]['ci95'][1]:.3f}]"
    L.append(f"| {n} | {c('Public')} | {c('Private')} | {rec.get(k,'none found')} | {g('Public')} | {g('Private')} |")
Path(out).write_text("\n".join(L) + "\n")
print("\n".join(L))
