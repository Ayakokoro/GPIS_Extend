"""Summarize paired Tungsten lattice benchmark folders (NumPy, optional Matplotlib).

python tools/summarize_lattice_acceleration.py outputs/lattice-acceleration/quick --output report --sheet
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

from benchmark_lattice_acceleration import MODES, load_rgb

PANELS = ("off", "legacy", "octree", "both")


def groups(folder, cases):
    """A missing seed splits the mode into its own group. Never intersect seed lists."""
    records = defaultdict(dict)
    with (folder / "measurements.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            case, mode, seed = row["case"], row["mode"], int(row["seed"])
            if cases and case not in cases:
                continue
            config = tuple(int(row[k]) for k in ("width", "height", "spp", "threads"))
            profiled = row["profiling"].lower() in ("true", "1")
            samples = records[config, profiled, case, mode]
            if seed in samples:
                raise ValueError(f"Duplicate measurement in {folder} for {case}, {mode}, seed {seed}")
            local = folder / case / str(seed) / mode / "render.pfm"
            row["path"] = local if local.exists() else folder / row["pfm"]
            samples[seed] = row

    result = defaultdict(lambda: defaultdict(dict))
    for (config, profiled, case, mode), samples in records.items():
        seeds = tuple(sorted(samples))
        result[config, profiled, seeds][case][mode] = [samples[s] for s in seeds]
    return result


def measure(modes, size, sheet):
    errors = defaultdict(Counter)
    averages = {}
    for seed_rows in zip(*modes.values(), strict=True):
        frames = {}
        for row in seed_rows:
            path, mode = row["path"], row["mode"]
            if row.get("sha256") and hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"PFM changed since benchmark at {path}")
            image = frames[mode] = load_rgb(path, size)
            if sheet and mode in PANELS:
                if mode not in averages:
                    averages[mode] = np.zeros_like(image)
                averages[mode] += image / len(modes[mode])

        for ref in ("octree", "off"):
            if ref not in frames:
                continue
            for mode, image in frames.items():
                delta = image - frames[ref]
                e = errors[mode, ref]
                e["mae"] += np.abs(delta).mean()
                e["signed"] += delta.mean()
                e["base"] += frames[ref].mean()
                e["exact"] += np.all(delta == 0, axis=2).sum()

    def comparison(mode, ref):
        if ref not in modes:
            return "—"
        e = errors[mode, ref]
        n = len(modes[mode])
        bias = f"{e['signed'] / e['base']:+.3%}" if e["base"] else "—"
        return f"{e['mae'] / n:.3g} / {bias} / {e['exact']}/{size[0] * size[1] * n}"

    times = {m: np.array([float(r["render_s"]) for r in rows]) for m, rows in modes.items()}
    lines = []
    for mode, rows in modes.items():
        speed = [f"{median(times[b] / times[mode]):.2f}×" if b in modes else "—" for b in ("legacy", "octree")]
        lines.append(
            [
                mode,
                f"{median(times[mode]):.5g}",
                f"{median(float(r['wall_s']) for r in rows):.5g}",
                *speed,
                comparison(mode, "octree"),
                comparison(mode, "off"),
            ]
        )
    return lines, averages


def work(rows):
    counts = Counter()
    for row in rows:
        path = row["path"].with_name("stats.json")
        if not path.exists():
            return None
        for medium in json.loads(path.read_text(encoding="utf8")):
            counts.update(medium)
    keys = (
        "flights",
        "noise_pieces",
        "tested_cubics",
        "band_jumps",
        "node_jumps",
        "knot_jumps",
        "knots_passed",
        "conditioned_jumps",
        "predictor_knots",
    )
    parts = [f"{counts[k] / len(rows):,.0f}" if k in counts else "—" for k in keys]
    for suffix in ("four", "two"):
        tries = counts["tried_" + suffix]
        parts.append(f"{counts['accepted_' + suffix] / tries:.1%} ({tries:,})" if tries else "—")
    return parts


def table(headers, rows):
    return "\n".join("| " + " | ".join(row) + " |" for row in [headers, ["---"] * len(headers), *rows])


def plot_sheet(path, panels, gain, difference):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(15, 2.45 * len(panels) + 0.8), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(panels), 5, squeeze=False)
    fig.suptitle(
        f"Mean radiance over seeds, display (x / (1+x))^(1/2.2)     |     Signed ΔY × {gain:g}, blue −1 to red +1"
    )
    for i, (label, frames) in enumerate(panels):
        base = difference or ("both" if "both" in frames else "off")
        for j, (ax, name) in enumerate(zip(axes[i], (*PANELS, "diff"))):
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=9)
            if name in frames:
                x = np.maximum(frames[name], 0)
                ax.imshow((x / (1 + x)) ** (1 / 2.2), origin="lower", interpolation="nearest")
            elif name == "diff" and base in frames and "octree" in frames:
                diff = (frames[base] - frames["octree"]) @ [0.2126, 0.7152, 0.0722]
                ax.imshow(gain * diff, cmap="bwr", origin="lower", vmin=-1, vmax=1, interpolation="nearest")
                name = f"ΔY ({base} − octree), max |ΔY| {np.abs(diff).max():.2g}"
            else:
                ax.text(0.5, 0.5, "unavailable", ha="center", va="center", color="0.5")
            ax.set_title(name, fontsize=10)
    fig.savefig(path, dpi=135)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--sheet", action="store_true", help="Also plot paired.png with Matplotlib.")
    parser.add_argument("--difference", choices=("both", "off"), help="Subtract octree from this mode.")
    parser.add_argument("--gain", type=float, default=32, help="Signed linear luminance difference gain.")
    args = parser.parse_args()
    if not np.isfinite(args.gain) or args.gain <= 0:
        parser.error("Specify a positive finite gain.")
    sections = [
        "# Tungsten lattice benchmark",
        "Times are median render and wall seconds. Speedups are medians of paired render-time ratios (reference / mode). Only equal seed sets within one run and configuration are paired. Profiling adds timing overhead.",
        "Each comparison reports linear RGB MAE averaged across seeds, signed change in mean RGB relative to the reference mean, and exact RGB pixel matches / total over all seeds. A dash indicates unavailable data.",
    ]
    panels = []
    for run in args.runs:
        for (config, profiled, seeds), cases in groups(run, args.cases).items():
            w, h, spp, threads = config
            setting = f"{w}×{h}, {spp} spp, {threads} threads"
            detail = "seeds " + ",".join(map(str, seeds)) + (" (profiled)" if profiled else "")
            sections.append(f"## {run.name} · {setting} · {detail}")
            data, stats = [], []
            for case, by_mode in cases.items():
                modes = dict(sorted(by_mode.items(), key=lambda item: MODES.index(item[0])))
                lines, averages = measure(modes, [w, h], args.sheet)
                data.extend([case, *line] for line in lines)
                if averages:
                    panels.append((f"{run.name} · {case}\n{setting}\n{detail}", averages))
                if profiled:
                    for mode, rows in modes.items():
                        values = work(rows)
                        if values:
                            stats.append([case, mode, *values])
            sections.append(
                table(
                    [
                        "Case",
                        "Mode",
                        "Net s",
                        "Wall s",
                        "vs legacy",
                        "vs octree",
                        "Error vs octree",
                        "Error vs off",
                    ],
                    data,
                )
            )
            if stats:
                sections.append(
                    "Work counters sum across media and average across seeds. Acceptance rates pool all attempts, with total attempts in parentheses."
                )
                sections.append(
                    table(
                        [
                            "Case",
                            "Mode",
                            "Flights",
                            "Pieces",
                            "Cubics",
                            "Band jumps",
                            "Node jumps",
                            "Knot jumps",
                            "Intervals passed",
                            "Conditioned jumps",
                            "Predictor knots",
                            "4-step acceptance",
                            "2-step acceptance",
                        ],
                        stats,
                    )
                )
    if len(sections) == 3:
        parser.error("No matching measurements.")
    args.output.mkdir(exist_ok=True, parents=True)
    if panels:
        plot_sheet(args.output / "paired.png", panels, args.gain, args.difference)
        sections.append(f"![Mean radiance and signed luminance difference ×{args.gain:g}](paired.png)")
    path = args.output / "summary.md"
    path.write_text("\n\n".join(sections) + "\n", encoding="utf8")
    print(path)


if __name__ == "__main__":
    main()
