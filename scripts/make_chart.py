"""Latency / size versus official-test mAP chart from results/students.csv (matplotlib only)."""
import csv, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = sys.argv[1] if len(sys.argv) > 1 else "results/students.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "media/latency_size_vs_ap.png"
rows = list(csv.DictReader(open(src)))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
for ax, (key, label, scale) in zip(axes, [("mac_latency_ms_cpuAndGPU", "Core ML latency per 16-frame window, Mac GPU (ms, median of 15)", 1.0),
                                          ("coreml_fp16_bytes", "Core ML fp16 package size (MB)", 1e-6)]):
    for r in rows:
        x = float(r[key]) * scale
        pub, prv = float(r["official_public_map"]), float(r["official_private_map"])
        ref = "reference" in r["model"]
        ax.plot([x, x], [pub, prv], color="#9aa3ad", lw=1, zorder=1)
        ax.scatter([x], [pub], marker="o", s=42, color="#c0392b" if ref else "#1f6fb2", zorder=2)
        ax.scatter([x], [prv], marker="s", s=42, color="#c0392b" if ref else "#1f6fb2", zorder=2)
        short = {"FastViT-T12 + temporal head": "T12 v1", "FastViT-SA12 v2": "SA12 v2", "FastViT joint-mid SA12": "SA12 joint"}
        name = r["model"].split(" (")[0]
        name = short.get(name, name.replace("A+ ViT-S last 8 frames", "A+ ViT-S 8f"))
        if "v1 run" in r["model"]:
            name += " v1"
        ax.annotate(name, (x, max(pub, prv)), textcoords="offset points", xytext=(-6, 6) if "v1 run" in r["model"] else (4, 5), fontsize=7.5)
    ax.axhline(0.90, color="#2e8b57", ls="--", lw=1)
    ax.set_xlabel(label, fontsize=9)
    ax.grid(alpha=0.25)
    ax.margins(x=0.14)
axes[0].text(axes[0].get_xlim()[0], 0.9025, " goal 0.90", color="#2e8b57", fontsize=8)
axes[0].set_ylabel("Nexar official test mAP (circle = public, square = private)")
fig.suptitle("Small collision students vs the ViT-S teacher family (red = ViT-S references, blue = students)", fontsize=10.5)
fig.text(0.5, 0.005, "Latency is Mac, not phone. mAP = mean AP over the three groups of solution.csv. Sources: see README footnotes.", ha="center", fontsize=7.5)
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
fig.savefig(out, dpi=140)
print("wrote", out)
