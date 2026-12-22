"""Paired CPU path-tracing experiments for Tungsten's cubic Lattice GPIS.

From a configured Tungsten checkout, e.g. on Windows:
  python tools/benchmark_lattice_acceleration.py --root . --exe build/Release/tungsten.exe \
      --output outputs/lattice-pairs --width 192 --spp 2 --threads 16 --seeds 41 73 137

--prepare-only needs only Python. Running also needs NumPy. Each generated
scene uses absolute paths, a private output directory and linear VDB means.
The inputs under gpis-scenes are never overwritten. --copy-assets stages a
private copy of all inputs referenced by the generated scenes (large for Statue).

Use --cases native-stationary native-varying to exercise the original CPU
lattice example JSONs and their 0.005 VDB with no GP/material conversion.
Dragon uses the converted world-space mean from outputs/dragon_gpis_preview/
lattice/dragon-mean.vdb or gpis-scenes/dragon/dragon-conditional-mean.vdb.
Supply --dragon-mean to select a different world-space 'sdf' grid. For a
checkout without a baked VDB, build target resample_sdf_mean and run:
  resample_sdf_mean gpis-scenes/dragon/dragon-sparse-conv-ensemble.json dragon-mean.vdb 0.0078125
Then pass --dragon-mean dragon-mean.vdb. For Shaderball, build bake_sdf_mean:
  bake_sdf_mean gpis-scenes/shaderball/shaderball-stationary-27.json knob.vdb 0.01
Then pass --shaderball-mean knob.vdb. The short stationary variant changes
only the correlation length. Its default gives ten lattice intervals across
one 0.01-wide voxel. Statue is opt-in and loads both shipped 1024 VDBs.
The optional chess-set case keeps both procedural ramps, including zero
amplitude endpoints. coffee-mug uses the two channels of cup-3.vdb with
linear interpolation and the original grid_nonstationary covariance scales.
Its GP material is the primary mirror throughout, omitting the alternate
volume phase. Statue similarly uses constant GP materials.

Use --modes octree nodes unified to compare the signed band, the original
node and knot tests, and the single-level joint test. All three share the
same band and lattice spacing. Unified predicts only before the right
endpoint. The legacy node and 4/2 predictors are separate baselines.
early_interior_knots excludes the landing knot. early_partial_jumps counts
jumps launched inside a piece. nonstationary_axial_convolutions counts
endpoint cache misses that evaluate a nonzero stencil.
tested_cubics counts intervals reaching total-field assembly. bezier_tests
counts calls to first(), bezier_rejections counts same-sign control hulls,
and root_refinements counts brackets entering Newton/bisection.

The timer printed by Tungsten excludes scene preparation. wall_s includes
startup, preprocessing and output. Compare times only within a case. PFM
errors are differences of paired linear RGB images, not per-ray hit errors.
Run with --lattice-info separately from timings to collect work counters.
"""

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import time


CASES = {
    "dragon": "dragon/dragon-sparse-conv-ensemble.json",
    "shaderball": "shaderball/shaderball-stationary-27.json",
    "shaderball-short": "shaderball/shaderball-stationary-27.json",
    "native-stationary": "shaderball.json",
    "native-varying": "shaderball-nonstationary.json",
    "statue": "statue/statue-sparse-conv-ensemble.json",
    "chess-set": "chess-set/chess-set-sparse-conv-ensemble.json",
    "coffee-mug": "coffee-mug/coffee-mug-ensemble-average.json",
}
DEFAULT_MODES = ("off", "legacy", "octree", "nodes", "adaptive", "both")
MODES = DEFAULT_MODES + ("conservative", "unified")
COPPER = {
    "type": "conductor",
    "eta": [0.200437697, 0.9240334304, 1.1022119527],
    "k": [3.9129485033, 2.4528477015, 2.1421879552],
}
# Native conductor optical constants from src/core/bsdfs/ComplexIorData.hpp.
IRIDIUM = {
    "type": "conductor",
    "eta": [3.0864098394, 2.0821938440, 1.6178866805],
    "k": [5.5921510077, 4.0671757150, 3.2672611269],
}


def flags(mode, args):
    return dict(
        geometry_pruning=mode != "off",
        geometry_pruning_mode="conservative" if mode in ("off", "conservative") else "three_sigma",
        lattice_band_sigma=args.band_sigma,
        lattice_leaf_size=args.leaf_size,
        lattice_octree=mode in ("octree", "nodes", "adaptive", "both", "unified"),
        lattice_node_sigma=6.0 if mode in ("nodes", "both", "unified") else 0.0,
        lattice_adaptive_steps=4 if mode in ("adaptive", "both") else 0,
        lattice_unified_skip=mode == "unified",
    )


def read_scene(path):
    # JSON with C/C++ comments. Preserve string literals, including escaped quotes.
    text = path.read_text(encoding="utf-8-sig")
    pattern = r'"(?:[^"\\]|\\.)*"|//[^\n]*|/\*.*?\*/'
    return json.loads(re.sub(pattern, lambda m: m[0] if m[0][0] == '"' else " ", text, flags=re.S))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def baked_path(args, name):
    if name == "dragon":
        override = args.dragon_mean
        candidates = (
            "outputs/dragon_gpis_preview/lattice/dragon-mean.vdb",
            "gpis-scenes/dragon/dragon-conditional-mean.vdb",
        )
    else:
        override = args.shaderball_mean
        candidates = ("gpis-scenes/shaderball/knob-mean-0.01.vdb",)
    if override is not None:
        return override.resolve(strict=True)
    for path in candidates:
        if (args.root / path).is_file():
            return args.root / path
    raise FileNotFoundError(f"Missing {name} SDF. Pass --{name}-mean. See the baking commands in --help.")


def mean_from_vdb(path):
    return dict(
        type="tabulated",
        volume=False,
        scale=1.0,
        offset=0.0,
        grid=dict(
            type="vdb",
            file=path.as_posix(),
            density_name="sdf",
            density_scale=1,
            emission_name="",
            normalize_size=False,
            request_sdf=False,
            interpolate="linear",
            integration_method="raymarching",
        ),
    )


def material(medium):
    bsdf = medium["phase_function"]["bsdf"]
    if bsdf["type"] == "conductor" and bsdf["material"] == "Cu":
        return COPPER
    if bsdf["type"] == "conductor" and bsdf["material"] == "Ir":
        return dict(IRIDIUM, albedo=[bsdf["albedo"]] * 3)
    if bsdf["type"] in ("lambert", "mirror"):
        return dict(type=bsdf["type"], albedo=bsdf["albedo"])
    raise ValueError(f"Unsupported GP material {bsdf}")


def convert_medium(medium, case, args):
    gp = medium["gaussian_process"]
    covariance = gp["covariance"]
    if case in ("statue", "chess-set", "coffee-mug"):
        # Keep local grid transform, density channel and mean offset. Tungsten's
        # lattice material is constant, so the auxiliary color field is omitted.
        mean = gp["mean"]
        mean.pop("color", None)
        mean["grid"].update(request_sdf=False, emission_name="", interpolate="linear")
        if case == "coffee-mug":
            covariance["grid"].update(request_sdf=False, emission_name="", interpolate="linear")
    else:
        mean = mean_from_vdb(baked_path(args, "dragon" if case == "dragon" else "shaderball"))
    if case == "shaderball-short":
        covariance["lengthScale"] = args.short_ell
    return dict(
        name=medium["name"],
        type="lattice_cubic_gpis",
        max_bounces=medium["max_bounces"],
        correlation_context="renewal+",
        inherit_full_gradient=False,
        lattice_multiresolution=args.two_level,
        lattice_spacing_in_ell=0.5,
        kernel_radius_in_ell=3.0,
        step_size=medium.get("step_size", 0.01),
        material=material(medium),
        gaussian_process=dict(type="standard", mean=mean, covariance=covariance),
    )


def prepare_case(args, case):
    native = case.startswith("native-")
    source = args.root / ("data/example-scenes/lattice-cubic-gpis" if native else "gpis-scenes") / CASES[case]
    scene = read_scene(source)
    if native:
        for m in scene["media"]:
            if m["type"] != "lattice_cubic_gpis":
                raise ValueError("Expected a native lattice scene")
            if args.two_level:
                m["lattice_multiresolution"] = True
    else:
        scene["media"] = [convert_medium(medium, case, args) for medium in scene["media"]]
    if args.dyadic:
        for medium in scene["media"]:
            medium["lattice_dyadic"] = True
    w, h = scene["camera"]["resolution"]
    scene["camera"]["resolution"] = [args.width, max(1, round(args.width * h / w))]
    # A tile-wide RNG causes one changed path length to scramble all
    # following pixels in the tile. Reset per (pixel, sample) for A/B tests.
    scene["integrator"].update(
        type="path_tracer", use_cuda_gpis=False, wavefront_gpis=False,
        independent_path_sampling=not args.tile_sampling,
    )
    scene["renderer"] = dict(
        output_file="render.png",
        hdr_output_file="render.pfm",
        overwrite_output_files=True,
        enable_resume_render=False,
        checkpoint_interval="0",
        timeout="0",
        adaptive_sampling=False,
        stratified_sampler=False,
        scene_bvh=True,
        spp=args.spp,
        spp_step=args.spp,
    )
    dependencies = {}

    def asset(value):
        src = (source.parent / value).resolve(strict=True)
        if args.copy_assets:
            # Preserve the board OBJ's relative MTL texture paths.
            rel = src.relative_to(source.parent) if src.is_relative_to(source.parent) else Path(src.name)
            target = args.output / "assets" / source.parent.name / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if str(src) not in dependencies:
                shutil.copy2(src, target)
                if src.suffix.lower() == ".obj" and src.with_suffix(".mtl").is_file():
                    shutil.copy2(src.with_suffix(".mtl"), target.with_suffix(".mtl"))
        else:
            target = src
        dependencies[str(src)] = target.as_posix()
        return target.as_posix()

    def resolve_assets(value):
        if isinstance(value, list):
            for item in value:
                resolve_assets(item)
        elif isinstance(value, dict):
            for key, item in value.items():
                if isinstance(item, str) and key in ("file", "emission", "albedo", "roughness", "bump"):
                    value[key] = asset(item)
                else:
                    resolve_assets(item)

    for group in ("media", "primitives", "bsdfs"):
        resolve_assets(scene[group])
    return scene, dict(
        source=source.as_posix(), assets=dependencies, resolution=scene["camera"]["resolution"]
    )


def prepare(args):
    tasks = []
    sources = {}
    for case in args.cases:
        template, sources[case] = prepare_case(args, case)
        for i, seed in enumerate(args.seeds):
            # Reverse alternate blocks so first-run overhead is less correlated
            # with the chosen method. All modes for a seed see identical inputs.
            for mode in args.modes if i % 2 == 0 else reversed(args.modes):
                folder = args.output / case / str(seed) / mode
                path = folder / "scene.json"
                cfg = copy.deepcopy(template)
                cfg["renderer"]["output_directory"] = folder.as_posix()
                for medium in cfg["media"]:
                    medium.update(flags(mode, args))
                command = [str(args.exe), "-r", "-t", str(args.threads), "-s", str(seed), str(path)]
                save(path, cfg)
                tasks.append(dict(case=case, seed=seed, mode=mode, command=command))
    save(
        args.output / "manifest.json",
        dict(
            root=str(args.root),
            cases=sources,
            threads=args.threads,
            spp=args.spp,
            lattice_info=args.lattice_info,
            independent_path_sampling=not args.tile_sampling,
            two_level=args.two_level,
            dyadic=args.dyadic,
            flags={m: flags(m, args) for m in args.modes},
            reference=args.reference,
            jobs=tasks,
        ),
    )
    return tasks


def load_rgb(path, expected):
    import numpy as np

    with path.open("rb") as stream:
        if stream.readline().strip() != b"PF":
            raise ValueError(f"Expected RGB PFM at {path}")
        w, h = map(int, stream.readline().split())
        scale = float(stream.readline())
        pixels = np.fromfile(stream, dtype="<f4" if scale < 0 else ">f4")
    if [w, h] != expected or pixels.size != w * h * 3 or scale == 0:
        raise ValueError(f"Wrong image size or scale at {path}")
    rgb = pixels.reshape((h, w, 3)).astype(np.float64) * abs(scale)
    if not np.isfinite(rgb).all() or not np.any(rgb):
        raise ValueError(f"Empty or nonfinite frame at {path}")
    return rgb


def render_seconds(log, spp):
    completed = re.findall(r"Completed (\d+)/(\d+) spp,\s+([0-9.]+)/", log)
    if not completed or tuple(map(int, completed[-1][:2])) != (spp, spp):
        raise RuntimeError("Tungsten did not complete the requested spp")
    # Shared.hpp prints progress in centiseconds and final times via
    # StringUtils::durationToString() with milliseconds or finer precision.
    times = re.findall(r"Finished render\. Render time\s+([^\r\n]+)", log)
    if not times:
        raise RuntimeError("Missing final render time")
    units = {"d": 86400, "h": 3600, "m": 60, "s": 1, "ms": 0.001}
    digits = re.findall(r"(\d+(?:\.\d+)?(?:e[+-]?\d+)?)(ms|s|m|h|d)\b", times[-1])
    total = sum(float(number) * units[key] for number, key in digits)
    if total <= 0 or abs(float(completed[-1][2]) - total) > max(0.1, total * 0.02):
        raise RuntimeError(f"Inconsistent render time {times[-1]!r}")
    return total


def run_one(args, task):
    path = Path(task["command"][-1])
    log_path = path.with_name("run.log")
    pfm = path.with_name("render.pfm")
    old_time = pfm.stat().st_mtime_ns if pfm.exists() else None
    env = os.environ.copy()
    env.pop("TUNGSTEN_LATTICE_STATS", None)
    if args.lattice_info:
        env["TUNGSTEN_LATTICE_STATS"] = "1"
    print(task["case"], task["seed"], task["mode"], flush=True)
    start = time.perf_counter()
    with log_path.open("wb") as stream:
        proc = subprocess.run(
            task["command"],
            cwd=args.exe.parent,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        )
    wall = time.perf_counter() - start
    if proc.returncode or not pfm.exists() or pfm.stat().st_mtime_ns == old_time:
        raise RuntimeError(f"Render failed or PFM not updated. Exit {proc.returncode}, see {log_path}")
    log = log_path.read_text(encoding="utf8", errors="replace")
    stats = [json.loads(value) for value in re.findall(r"LATTICE_STATS\s+(\{[^\r\n]*\})", log)]
    if args.lattice_info:
        if not stats:
            raise RuntimeError(f"No LATTICE_STATS records in {log_path}. Check the renderer version.")
        save(path.with_name("stats.json"), stats)
    sec = render_seconds(log, args.spp)
    print(f"  render {sec:.4f} s, wall {wall:.4f} s", flush=True)
    return dict(
        case=task["case"],
        seed=task["seed"],
        mode=task["mode"],
        render_s=sec,
        wall_s=wall,
        width=args.width,
        spp=args.spp,
        threads=args.threads,
        profiling=args.lattice_info,
        pfm=str(pfm),
        sha256=hashlib.sha256(pfm.read_bytes()).hexdigest(),
    )


def compare(rows, reference):
    import numpy as np

    lookup = {row["mode"]: row for row in rows}
    base = lookup[reference]
    resolution = read_scene(Path(base["pfm"]).with_name("scene.json"))["camera"]["resolution"]
    images = {m: load_rgb(Path(r["pfm"]), resolution) for m, r in lookup.items()}
    for mode, row in lookup.items():
        rgb = images[mode]
        row.update(
            reference=reference,
            height=resolution[1],
            mean_rgb=float(rgb.mean()),
            speedup=base["render_s"] / row["render_s"],
            wall_speedup=base["wall_s"] / row["wall_s"],
        )
        for label, ref in (("", reference), ("legacy_", "legacy"), ("octree_", "octree")):
            if ref not in lookup:
                continue
            diff = rgb - images[ref]
            row[label + "changed_pixels"] = int(np.any(diff != 0, axis=-1).sum())
            row[label + "mae"] = float(np.abs(diff).mean())
            row[label + "rmse"] = float(np.sqrt(np.square(diff).mean()))
            row[label + "max_abs"] = float(np.abs(diff).max())
            row[label + "pfm_equal"] = row["sha256"] == lookup[ref]["sha256"]


def write_results(args, records):
    aggregate = []
    for case in args.cases:
        for mode in args.modes:
            subset = [x for x in records if x["case"] == case and x["mode"] == mode]
            if not subset:
                continue
            row = dict(case=case, mode=mode, seeds=len(subset), reference=args.reference)
            for key in ("render_s", "wall_s", "speedup", "wall_speedup"):
                row["median_" + key] = statistics.median(x[key] for x in subset)
            for name in ("", "legacy_", "octree_"):
                if name + "changed_pixels" not in subset[0]:
                    continue
                row[name + "changed_pixels"] = sum(x[name + "changed_pixels"] for x in subset)
                row[name + "mean_mae"] = statistics.mean(x[name + "mae"] for x in subset)
                row[name + "mean_rmse"] = statistics.mean(x[name + "rmse"] for x in subset)
                row[name + "max_abs"] = max(x[name + "max_abs"] for x in subset)
            aggregate.append(row)
    for name, data in (("measurements", records), ("summary", aggregate)):
        with (args.output / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
        save(args.output / (name + ".json"), data)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--exe", type=Path, help="Renderer executable. Relative to --root.")
    p.add_argument("--output", type=Path, required=True, help="Destination, relative to current directory.")
    p.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES)[:3])
    p.add_argument("--width", type=int, default=192)
    p.add_argument("--spp", type=int, default=2)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--seeds", nargs="+", type=int, default=[41, 73, 137])
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(DEFAULT_MODES))
    p.add_argument("--band-sigma", type=float, default=3.0)
    p.add_argument("--leaf-size", type=int, choices=(1, 2, 4, 8), default=1)
    p.add_argument("--two-level", action="store_true", help="Use procedural two-level kernels with off/legacy/octree/nodes.")
    p.add_argument("--dyadic", action="store_true", help="Use nested 2:1 levels anchored at the minimum length (implies --two-level).")
    p.add_argument("--short-ell", type=float, default=0.002)
    p.add_argument("--dragon-mean", type=Path)
    p.add_argument("--shaderball-mean", type=Path)
    p.add_argument("--copy-assets", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--lattice-info", action="store_true")
    p.add_argument("--tile-sampling", action="store_true", help="Reproduce older tile-wide RNG runs.")
    args = p.parse_args()
    if not 0 < args.band_sigma < float("inf"):
        p.error("--band-sigma must be positive and finite")
    if args.dyadic:
        args.two_level = True
    if args.two_level and (set(args.cases) - {"dragon", "statue", "chess-set", "native-varying"} or
                           set(args.modes) & {"adaptive", "both", "unified"}):
        p.error("use --two-level with procedural cases and without adaptive/both/unified")
    if min(args.width, args.threads, args.spp) < 1 or not 0 < args.short_ell < float("inf"):
        p.error("width, threads, spp and short-ell must be positive and finite")
    if any(s < 0 or s > 2147483647 for s in args.seeds):
        p.error("Tungsten -s expects a nonnegative signed 32-bit integer")
    if any(len(set(values)) != len(values) for values in (args.modes, args.cases, args.seeds)):
        p.error("duplicate cases, modes or seeds would overwrite paired runs")
    args.root = args.root.resolve(strict=True)
    args.output = args.output.resolve()
    args.exe = (args.root / (args.exe or "build/Release/tungsten.exe")).resolve(strict=not args.prepare_only)
    args.reference = next((m for m in ("off", "legacy", "octree") if m in args.modes), args.modes[0])
    tasks = prepare(args)
    print(f"Prepared {len(tasks)} scenes in {args.output}", flush=True)
    if args.prepare_only:
        return
    all_rows = []
    pending = []
    for task in tasks:
        pending.append(run_one(args, task))
        if len(pending) == len(args.modes):
            compare(pending, args.reference)
            all_rows.extend(pending)
            write_results(args, all_rows)
            pending = []


if __name__ == "__main__":
    main()
