"""Table of the s10 metrics (metrics_{refined,coarse}.json) of the ARCTIC-only split model and the mixed versions.

    python scripts/eval/compare_versions.py [--out file.md] ["name=eval folder" ...]
"""
import argparse
import json
import os.path as osp

METRICS = ["Acc_top1", "Acc_top3", "FID", "Diversity", "Multimodality", "Multimodality_IMoS", "IV", "ID", "CR"]
RUNS = [("ARCTIC only", "outputs/arctic_split/eval"),
        ("ARCTIC only ep275 (ARCTIC samples of it2700)", "outputs/arctic_split_ep275/eval"),
        ("mixed it2700 (same steps)", "outputs/arctic_hoigen_it2700/eval"),
        ("mixed it11300 (same ARCTIC samples)", "outputs/arctic_hoigen_it11300/eval")]


def row(name, summary):
    return f"| {name} | " + " | ".join(
        f"{summary[m]['mean']:.3f} ± {summary[m]['ci95']:.3f}" if m in summary else "-" for m in METRICS) + " |"


p = argparse.ArgumentParser()
p.add_argument("--out")
p.add_argument("runs", nargs="*")
args = p.parse_args()
runs = list(RUNS)
for r in args.runs:
    name, folder = r.split("=", 1)
    if osp.normpath(folder) not in [osp.normpath(f) for _, f in runs]:
        runs.append((name, folder))
lines = []
for stage, title in (("refined", "With refiner"), ("coarse", "Without refiner")):
    lines += [f"## {title}", "", "| | " + " | ".join(METRICS) + " |", "|" + "---|" * (len(METRICS) + 1)]
    gt_done, settings = False, None
    for name, folder in runs:
        path = osp.join(folder, f"metrics_{stage}.json")
        if not osp.exists(path):
            continue
        with open(path) as f:
            d = json.load(f)
        if not gt_done:
            lines.append(row("ground truth", d["gt"]))
            gt_done, settings = True, (d["settings"], d["classifier"])
        same = "" if (d["settings"], d["classifier"]) == settings else " (DIFFERENT eval settings)"
        lines.append(row(f"{name}, {len(d['files'])} repeats{same}", d["generated"]))
    lines.append("")
lines.append("Mean ± 95% interval over the repeats. IV cm^3, ID cm, CR %; FID, IV and ID lower is better, accuracy "
             "higher, Diversity / Multimodality closer to the ground truth. Multimodality_IMoS: as IMoS's code computes it "
             "(grouped by the classifier's predicted action, divided by all 11 classifier classes).")
text = "\n".join(lines) + "\n"
print(text)
if args.out:
    with open(args.out, "w") as f:
        f.write(text)
