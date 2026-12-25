"""Offline, descriptive comparison of archived single-client Qdrant trials."""
import csv
from decimal import Decimal
from pathlib import Path
from statistics import mean, stdev

root = Path(__file__).resolve().parent
folder = root / "extension"
blocks = {}
with (folder / "trials.csv").open(encoding="utf-8-sig", newline="") as f:
    for r in csv.DictReader(f):
        if r["phase"] not in ("tune", "test") or r["mode"] not in ("80", "320"):
            continue
        key = r["phase"], int(r["trial"]), r["mode"]
        value = Decimal(r["mean_ms"])
        if key in blocks or r["clients"] != "1" or not value.is_finite() or value <= 0:
            raise ValueError(f"Invalid or duplicate block {key}")
        blocks[key] = value
if len(blocks) != 20:
    raise ValueError("Expected 20 single-client blocks")

print("Qdrant | Offline paired latency analysis | extension/trials.csv")
print("Difference = ef 80 minus ef 320 (ms). Positive favours ef 320.")
pairs, summary = [], []
for phase in ("tune", "test"):
    print(f"\n{phase.upper()}    Round     ef 80     ef 320    Difference   Faster")
    differences = []
    for i in range(1, 6):
        a, b = (blocks[phase, i, mode] for mode in ("80", "320"))
        delta = a - b
        differences.append(delta)
        winner = "320" if delta > 0 else "80" if delta < 0 else "tie"
        pairs.append((phase, i, a, b, delta, winner))
        print(f"          {i}    {a:9.4f}  {b:9.4f}    {delta:+9.6f}   {winner}")
    mu, sd = mean(differences), stdev(differences)
    pos = [x for x in differences if x > 0]
    neg = [-x for x in differences if x < 0]
    print(f"Mean {mu:+.3f} ms | Sample SD {sd:.3f} ms | Wins: ef 80 = {len(neg)}, ef 320 = {len(pos)}")
    print(f"Sum of winning margins: ef 80 = {sum(neg):.3f} ms, ef 320 = {sum(pos):.3f} ms")
    summary.append((phase, len(differences), mu, f"{sd:.9f}", len(neg), len(pos),
                    differences.count(0), sum(neg), sum(pos)))

def save(name, header, rows):
    with (folder / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)

save("paired_rounds.csv", "phase trial ef80_ms ef320_ms difference_ms faster_ef", pairs)
save("paired_summary.csv", "phase n mean_ms sample_sd_ms wins80 wins320 ties sum_margin80_ms sum_margin320_ms", summary)
print("\nSaved extension/paired_rounds.csv and extension/paired_summary.csv")
print("Retrospective comparison only. No retuning or new database requests.")
