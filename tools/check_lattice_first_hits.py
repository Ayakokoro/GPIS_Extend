"""Check paired, unconditioned first hits in single-medium benchmark scenes.

Build lattice_first_hit_probe from the same sources as the renderer first.
python tools/check_lattice_first_hits.py --output outputs/first-hits --five-sigma
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess

CASES = ("dragon", "shaderball", "shaderball-short")
SETTINGS = (
    "geometry_pruning",
    "geometry_pruning_mode",
    "lattice_octree",
    "lattice_band_sigma",
    "lattice_node_sigma",
    "lattice_adaptive_steps",
)
MODES = {
    "off": (False, "conservative", False, 3, 0, 0),
    "octree": (True, "three_sigma", True, 3, 0, 0),
    "both": (True, "three_sigma", True, 3, 6, 4),
}


def make_rays(scene, grid):
    boxes = [p for p in scene["primitives"] if p.get("name") == "processBox"]
    if len(boxes) != 1 or boxes[0]["type"] != "cube" or boxes[0]["int_medium"] != scene["media"][0]["name"]:
        raise ValueError("Expected a single processBox cube containing the lattice medium")
    transform = boxes[0]["transform"]
    center = transform["position"]
    scale = transform["scale"]
    if isinstance(scale, (int, float)):
        scale = [scale] * 3
    if (
        any(transform.get("rotation", []))
        or len(center) != 3
        or len(scale) != 3
        or not all(math.isfinite(x) and x > 0 for x in scale)
    ):
        raise ValueError("Expected an axis-aligned processBox with positive dimensions")
    # Tungsten Cube uses the transform scale as full extents.
    low = [center[k] - scale[k] / 2 for k in range(3)]
    for axis, label in enumerate("xyz"):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        for i in range(grid):
            for j in range(grid):
                origin = low.copy()
                origin[u] += (i + 0.5) * scale[u] / grid
                origin[v] += (j + 0.5) * scale[v] / grid
                yield dict(
                    name=f"{label}_{i}_{j}",
                    origin=origin,
                    direction=[int(k == axis) for k in range(3)],
                    length=scale[axis],
                )


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


def prepare(folder, output, args):
    output.mkdir(exist_ok=True, parents=True)
    paths = {mode: folder / mode / "scene.json" for mode in MODES}
    scenes = {mode: json.loads(path.read_text(encoding="utf8")) for mode, path in paths.items()}
    baseline = None
    for mode, scene in scenes.items():
        path = paths[mode]
        (medium,) = scene["media"]
        if medium.get("type") != "lattice_cubic_gpis" or tuple(medium.get(k) for k in SETTINGS) != MODES[mode]:
            raise ValueError(f"Unexpected medium or acceleration settings at {path}")
        inputs = ({k: v for k, v in medium.items() if k not in SETTINGS}, scene["primitives"])
        if baseline is not None and baseline != inputs:
            raise ValueError(f"Non-acceleration settings differ at {path}")
        baseline = inputs
    if args.five_sigma:
        wider = scenes["octree"]
        wider["media"][0]["lattice_band_sigma"] = 5.0
        wider["renderer"]["output_directory"] = output.as_posix()
        paths["octree5"] = output / "octree5.json"
        save_json(paths["octree5"], wider)
    rays = list(make_rays(scenes["off"], args.grid))
    spec = output / "rays.json"
    save_json(spec, dict(samples=args.samples, seed=args.seed, rays=rays))
    queries = {(ray["name"], i): ray["length"] for ray in rays for i in range(args.samples)}
    return paths, spec, queries


def read_hits(path, queries):
    hits = {}
    with path.open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["ray"], int(row["realization"])
            if key not in queries or key in hits:
                raise ValueError(f"Unexpected or repeated query {key} in {path}")
            hit = float(row["distance"]) if row["distance"] else None
            if hit is not None and not 0 <= hit < queries[key]:
                raise ValueError(f"Invalid distance {hit} for {key} in {path}")
            hits[key] = hit
    if len(hits) != len(queries):
        raise ValueError(f"Incomplete results in {path}")
    return hits


def compare(ref, test, tolerance):
    paired = [(d, test[key]) for key, d in ref.items()]
    deltas = [abs(a - b) for a, b in paired if a is not None and b is not None]
    lost = sum(a is not None and b is None for a, b in paired)
    gained = sum(a is None and b is not None for a, b in paired)
    return [
        len(ref),
        len(deltas) + lost,
        len(deltas) + gained,
        lost,
        gained,
        len(deltas),
        sum(d > tolerance for d in deltas),
        f"{max(deltas):.6g}" if deltas else "—",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--run",
        type=Path,
        default=Path("outputs/lattice-acceleration/paired"),
        help="Benchmark folder relative to root",
    )
    parser.add_argument(
        "--exe",
        type=Path,
        default=Path("build/Release/lattice_first_hit_probe" + (".exe" if os.name == "nt" else "")),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--scene-seed", type=int, default=41, help="Benchmark scene subfolder")
    parser.add_argument("--seed", type=int, default=41, help="Probe sampler seed")
    parser.add_argument("--grid", type=int, default=10, help="Rays per side of each face")
    parser.add_argument("--samples", type=int, default=8, help="Independent realizations per ray")
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--five-sigma", action="store_true", help="Also check an octree copy with a 5σ band")
    parser.add_argument("--dry-run", action="store_true", help="Write inputs only")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32 or min(args.grid, args.samples) < 1 or not 0 <= args.tolerance < math.inf:
        parser.error("Expected a uint32 seed, positive grid and samples, and a nonnegative finite tolerance")
    exe = (args.root / args.exe).resolve()
    run = (args.root / args.run).resolve()
    output = args.output.resolve()
    if not args.dry_run and not exe.is_file():
        parser.error(f"Build lattice_first_hit_probe first, missing {exe}")

    report = [
        "# Paired first-hit check",
        "",
        f"Input {run.name}, scene seed {args.scene_seed}. Each mode traces a {args.grid}×{args.grid} grid inward from each minimum x, y and z face with {args.samples} realizations per ray. All modes reuse sampler seed {args.seed}, ray order and realization indices.",
        "",
        "Unconditioned first flights only. Arrows go from the reference to the tested mode. Distance changes use absolute world units on common hits. The off reference still uses the finite lattice kernel.",
        "",
        f"| Case | Reference | Test | Queries | Ref hits | Test hits | Hit→miss | Miss→hit | Common hits | Δt > {args.tolerance:g} | Max Δt |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case in args.cases:
        folder = run / case / str(args.scene_seed)
        paths, spec, queries = prepare(folder, output / case, args)
        print(f"{case}  {len(queries)} queries per mode  {', '.join(paths)}  {spec}", flush=True)
        if args.dry_run:
            continue
        hits = {}
        for mode, path in paths.items():
            csv_path = output / case / f"{mode}.csv"
            subprocess.run([exe, path, spec, csv_path], cwd=exe.parent, check=True)
            hits[mode] = read_hits(csv_path, queries)
        pairs = [("off", "octree"), ("octree", "both"), ("off", "both")]
        if args.five_sigma:
            pairs.append(("off", "octree5"))
        for ref, test in pairs:
            values = compare(hits[ref], hits[test], args.tolerance)
            report.append("| " + " | ".join(map(str, [case, ref, test, *values])) + " |")
    if not args.dry_run:
        (output / "summary.md").write_text("\n".join(report) + "\n", encoding="utf8")
        print(output / "summary.md")


if __name__ == "__main__":
    main()
