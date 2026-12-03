import argparse
import ctypes
from datetime import datetime, timezone
from functools import wraps
import json
from math import isfinite, nan
from multiprocessing import get_context
import os
from pathlib import Path
import runpy
from shlex import join, split
import subprocess
import sys
import tempfile
from time import perf_counter

sys.dont_write_bytecode = True

BASE = Path(__file__).resolve().parent
INPUT_DIR = BASE / "panos"
OUTPUT_DIR = BASE / "results"
BUILD_DIR = Path(os.environ.get("ERP_BUILD_DIR", BASE / ".erp_build")).resolve()
SAMPLE_INTERVAL = 0.1
TIMING_STAGES = {
    "_initialize_gpu": "Runtime and CUDA setup",
    "load_public_inputs": "Image decode and GPU upload",
    "extract_rgb_features": "CudaSift feature extraction",
    "_match_on_device": "Descriptor matching",
    "_verify_compact_matches": "RANSAC and relative rotations",
    "infer_capture_slots": "Slot assignment",
    "correct_lens_shading": "Vignetting correction",
    "labelled_match_pairs": "Slot neighbor selection",
    "fit_feature_poses": "Feature rotation graph",
    "_analytical_feature_gn": "Feature bundle adjustment",
    "fit_weak_views": "Weak view completion",
    "direct_refine": "Overlap observations",
    "_exposure_samples": "Exposure estimation",
    "_pack_observations": "Photometric refinement",
    "anchor_frame": "Anchor rotation",
    "render_erp": "ERP rendering and download",
    "imencode": "PNG encoding and save",
}


def system_memory_mib():
    memory = {}
    with open("/proc/meminfo") as info:
        for line in info:
            name, _, value = line.partition(":")
            if name in ("MemTotal", "MemAvailable"):
                memory[name] = int(value.split()[0])
    return (memory["MemTotal"] - memory["MemAvailable"]) / 1024


def resident_memory_mib(status_path):
    try:
        with status_path.open() as status:
            for line in status:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except (FileNotFoundError, ProcessLookupError):
        pass
    return nan


def profile_reconstruction(images, output, connection):
    current = TIMING_STAGES["_initialize_gpu"]
    boundary = perf_counter()
    durations = {}

    import make_erp as erp

    def mark(stage):
        nonlocal current, boundary
        if current == stage:
            return
        erp.jax.block_until_ready(erp.jax.live_arrays("gpu"))
        now = perf_counter()
        durations[current] = durations.get(current, 0.) + now - boundary
        current, boundary = stage, now

    def instrument(owner, name, label):
        original = getattr(owner, name)

        @wraps(original)
        def profiled(*args, **kwargs):
            if name == "fit_weak_views" and not kwargs["slots_known"]:
                return original(*args, **kwargs)
            if name == "_pack_observations" and current != TIMING_STAGES["_exposure_samples"]:
                return original(*args, **kwargs)
            mark(label)
            return original(*args, **kwargs)

        setattr(owner, name, profiled)

    with connection:
        for name, label in TIMING_STAGES.items():
            instrument(erp.cv2 if name == "imencode" else erp, name, label)
        with open(os.devnull, "w") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())
        erp.make_erp(images, output)
        mark(None)
        connection.send(durations)


def sample_reconstruction(images, output):
    context = get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    with receiver, sender:
        samples = [(0., system_memory_mib(), 0.)]
        process = context.Process(target=profile_reconstruction, args=(images, output, sender))
        start = perf_counter()
        process.start()
        sender.close()
        status_path = Path("/proc") / str(process.pid) / "status"
        while process.exitcode is None:
            elapsed = perf_counter() - start
            samples.append((elapsed, system_memory_mib(), resident_memory_mib(status_path)))
            process.join(SAMPLE_INTERVAL)
        elapsed = perf_counter() - start
        status = process.exitcode
        process.close()
        durations = receiver.recv() if status == 0 else {}

    return samples, durations, elapsed, status


def save_memory_plot(samples, output_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times, system, process = zip(*samples)
    measurements = [
        ("System RAM in use (includes shared GPU memory on Jetson)", system, "#38699a"),
        ("Reconstruction process RSS", process, "#38866f"),
    ]
    measurements = [series for series in measurements if any(isfinite(value) for value in series[1])]
    fig, axes = plt.subplots(len(measurements), 1, figsize=(11, 2.55 * len(measurements)),
                             sharex=True, squeeze=False, layout="constrained")
    for axis, (title, values, color) in zip(axes.flat, measurements, strict=True):
        peak_index = max((i for i, value in enumerate(values) if isfinite(value)), key=values.__getitem__)
        peak_time, peak_value = times[peak_index], values[peak_index]
        axis.plot(times, values, color=color, linewidth=1.5)
        axis.scatter(peak_time, peak_value, color=color, edgecolors="white", zorder=3)
        left = peak_time > times[-1] / 2
        axis.annotate(f"Peak {peak_value:,.0f} MiB at {peak_time:.2f} s", (peak_time, peak_value),
                      textcoords="offset points", xytext=(-9 if left else 9, 11),
                      ha="right" if left else "left", fontsize=9, color=color,
                      bbox=dict(facecolor="white", edgecolor="none", pad=1))
        axis.set(title=title, ylabel="MiB")
        axis.margins(x=.02, y=.2)
        axis.spines[["right", "top"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(alpha=.2)
    axes[-1, 0].set_xlabel("Profiling elapsed time (s)")

    save_figure(fig, output_path)


def save_timing_plot(durations, elapsed, output_path, failed_sets):
    import matplotlib.pyplot as plt

    rows = [(stage, durations[stage]) for stage in TIMING_STAGES.values() if stage in durations]
    if not rows:
        fig, axis = plt.subplots(figsize=(14, 4))
        axis.set_axis_off()
        axis.set_title("Profiled reconstruction stages")
        axis.text(.5, .5, f"Stage timings unavailable\nProfile process wall time {elapsed:.3f} s",
                  ha="center", va="center", transform=axis.transAxes)
        save_figure(fig, output_path)
        return

    stages, seconds = zip(*rows)
    total = sum(seconds)
    fig, (chart, table_axis) = plt.subplots(1, 2, figsize=(14, max(4, .36 * (len(rows) + 3))),
                                            width_ratios=(1.05, 1), layout="constrained")

    bars = chart.barh(range(len(rows)), seconds, color="#38699a")
    chart.set(yticks=range(len(rows)), yticklabels=stages, xlabel="Wall time (s)",
              title="Profiled reconstruction stages", xlim=(0, max(seconds) * 1.20))
    if failed_sets:
        chart.set_title("Profiled reconstruction stages (completed sets)")
    chart.invert_yaxis()
    chart.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
    chart.set_axisbelow(True)
    chart.grid(axis="x", alpha=.2)
    chart.spines[["right", "top"]].set_visible(False)

    table_axis.set_axis_off()
    cells = [[stage, f"{duration:.3f}", f"{100 * duration / total:.1f}%"] for stage, duration in rows]
    cells.extend([["Total profiled stages", f"{total:.3f}", "100%"],
                  ["Profile process wall time", f"{elapsed:.3f}", ""]])
    table = table_axis.table(cellText=cells, colLabels=["Stage", "Seconds", "Share of stages"],
                             colWidths=[.60, .20, .20], cellLoc="right", bbox=(0, .055, 1, .90))
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        if column == 0:
            cell.get_text().set_ha("left")
        if row in (0, len(cells) - 1, len(cells)):
            cell.get_text().set_weight("bold")
            cell.set_facecolor("#e1e6eb")
        elif row % 2:
            cell.set_facecolor("#f2f5f7")

    save_figure(fig, output_path)


def save_figure(fig, output_path):
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_path.parent) as directory:
        staged = Path(directory) / output_path.name
        fig.savefig(staged, dpi=180)
        staged.replace(output_path)
    plt.close(fig)


def save_summary_plot(summary_path, output_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = json.loads(summary_path.read_text())
    rows = summary["sets"]
    names = [row["set"] for row in rows]
    scores = [row.get("score") for row in rows]
    seconds = [row["seconds"] for row in rows]
    mean_score = summary.get("mean_quality")
    mean_seconds = summary["mean_seconds"]
    total = sum(seconds)
    fig, (score_axis, time_axis) = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    score_bars = score_axis.bar(names, [score if score is not None else 0 for score in scores], color="#a37a3c")
    time_bars = time_axis.bar(names, seconds, color="#38699a")
    label_background = dict(facecolor="white", edgecolor="none", pad=1)
    score_axis.bar_label(score_bars, labels=[f"{score:.2f}" if score is not None else "N/A" for score in scores],
                         padding=4, fontsize=9, bbox=label_background)
    time_labels = [f"{row['seconds']:.2f}" if row["status"] == "ok" else
                   f"{row['seconds']:.2f}\n{row['status']}" for row in rows]
    time_axis.bar_label(time_bars, labels=time_labels, padding=4, fontsize=9, bbox=label_background)
    score_axis.set(title="Official reference score", ylabel="Points", ylim=(0, 110), yticks=range(0, 101, 20))
    time_axis.set(title="Official end-to-end reconstruction time", ylabel="Seconds",
                  ylim=(0, 1.22 * max(max(seconds), mean_seconds)))
    if mean_score is not None:
        score_axis.axhline(mean_score, color="#333333", linestyle="--", linewidth=1,
                           label=f"Mean {mean_score:.2f}")
        score_axis.legend(loc="lower right")
    time_axis.axhline(mean_seconds, color="#333333", linestyle="--", linewidth=1,
                      label=f"Mean {mean_seconds:.2f} s")
    total_label = f"Total elapsed {total:.2f} s"
    if any(row["status"] != "ok" for row in rows):
        counted = sum(row["seconds"] if row["status"] == "ok" else summary["limit_s"] for row in rows)
        total_label += f"\nTotal used in mean {counted:.2f} s"
    time_axis.legend(title=total_label, loc="upper right")

    for axis in (score_axis, time_axis):
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=.22)
        axis.spines[["right", "top"]].set_visible(False)

    save_figure(fig, output_path)



def evaluation_pids():
    parents = {}
    uid = os.getuid()
    for process in Path("/proc").glob("[0-9]*"):
        if not process.name.isdecimal():
            continue
        try:
            if process.stat().st_uid != uid:
                continue
            fields = (process / "stat").read_text(errors="replace").rpartition(") ")[2].split()
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if fields[0] != "Z":
            parents.setdefault(int(fields[1]), []).append(int(process.name))

    pending = [os.getpid()]
    descendants = set()
    while pending:
        children = parents.get(pending.pop(), ())
        pending.extend(children)
        descendants.update(children)
    return descendants


def run_scoped_evaluator():
    from unittest.mock import patch

    set_child_subreaper = 36
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(set_child_subreaper, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "Cannot scope the evaluator's process cleanup")

    run = subprocess.run
    uid = str(os.getuid())
    expected_query = ["ps", "-U", uid, "-o", "pid="]

    def scoped_run(command, *args, **kwargs):
        if isinstance(command, list) and command[:1] == ["ps"]:
            if command != expected_query:
                raise RuntimeError("Unexpected process query in run_eval.py")
            stdout = "\n".join(str(pid) for pid in sorted(evaluation_pids()))
            return subprocess.CompletedProcess(command, 0, stdout=stdout)
        return run(command, *args, **kwargs)

    script = BASE / "run_eval.py"
    sys.argv[0] = str(script)
    with patch.object(subprocess, "run", scoped_run):
        runpy.run_path(str(script), run_name="__main__")


def run_official(sets_dir, output_dir, jobs, only=None):
    paths = [path for name, images in jobs for path in (images, output_dir / f"{name}.png")]
    if any("'" in str(path) for path in paths):
        raise ValueError("The official shell command requires input and output paths without single quotes")

    command = join([sys.executable, str(BASE / "main.py"), "--images", "{images}", "--out", "{out}"])
    evaluator = [sys.executable, "-c", "from make_plot import run_scoped_evaluator; run_scoped_evaluator()",
                 "--sets", str(sets_dir), "--out", str(output_dir), "--cmd", command, "--score"]
    if only is not None:
        evaluator.extend(("--only", only))
    subprocess.run(evaluator, cwd=BASE, check=True)
    return output_dir / "summary.json"


def matches_official_summary(summary_path, jobs):
    if not summary_path.is_file():
        return False

    try:
        summary = json.loads(summary_path.read_text())
        rows = summary["sets"]
        if [row["set"] for row in rows] != [name for name, _ in jobs]:
            return False
        command = summary["cmd"]
        if not isinstance(command, str) or not any(Path(token).name == "main.py" for token in split(command)):
            return False
        if not all(isfinite(summary[key]) for key in ("mean_seconds", "limit_s")):
            return False
        if "mean_quality" in summary and not isfinite(summary["mean_quality"]):
            return False

        for row, (name, images) in zip(rows, jobs, strict=True):
            if not isfinite(row["seconds"]) or ("score" in row and not isfinite(row["score"])):
                return False
            dataset = images.parent.parent.resolve()
            if row["status"] == "ok" and (dataset / "hidden").is_dir() and "score" not in row:
                return False
            score_path = summary_path.with_name(f"{name}.json")
            if score_path.is_file():
                score = json.loads(score_path.read_text())
                if Path(score["set"]).resolve() != dataset:
                    return False
    except (KeyError, TypeError, ValueError):
        return False

    return True


def cache_snapshot():
    return {
        "directory": str(BUILD_DIR),
        "jax_directory_exists": (BUILD_DIR / "jax").is_dir(),
        "jax_entries": sum(1 for _ in (BUILD_DIR / "jax").glob("*-cache")),
        "cuda_libraries": sorted(path.name for path in BUILD_DIR.glob("erp_sm*.so")),
    }


def run_profile(jobs, output_dir):
    plot_dir = output_dir / "plot"
    samples, durations, failed_sets = [], {}, {}
    elapsed_total = 0.
    with tempfile.TemporaryDirectory(dir=output_dir) as directory:
        prediction = Path(directory) / "erp.png"
        for name, images in jobs:
            case_samples, case_durations, elapsed, status = sample_reconstruction(images, prediction)
            samples.extend((elapsed_total + t, system, rss) for t, system, rss in case_samples)
            elapsed_total += elapsed
            prediction.unlink(missing_ok=True)
            if status:
                failed_sets[name] = status
                continue
            for stage, duration in case_durations.items():
                durations[stage] = durations.get(stage, 0.) + duration

    save_memory_plot(samples, plot_dir / "memory.png")
    save_timing_plot(durations, elapsed_total, plot_dir / "timing.png", failed_sets)
    return elapsed_total, failed_sets


def main():
    parser = argparse.ArgumentParser(description="Save all ERP plots using official scores and a separate profile")
    parser.add_argument("--images", type=Path, default=INPUT_DIR, help="dataset root or one public/images directory")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR, help="report directory")
    args = parser.parse_args()

    images = args.images.resolve()
    output_dir = args.out.resolve()
    datasets = sorted(path for path in images.iterdir() if (path / "public" / "images").is_dir())
    only = None
    if datasets:
        sets_dir = images
        jobs = [(dataset.name, dataset / "public" / "images") for dataset in datasets]
    elif images.name == "images" and images.parent.name == "public":
        dataset = images.parent.parent
        sets_dir, only = dataset.parent, dataset.name
        jobs = [(only, images)]
    else:
        parser.error("official evaluation needs a dataset root or a set's public/images directory")

    output_dir.mkdir(parents=True, exist_ok=True)
    reports = {
        "python": sys.executable,
        "machine": os.uname().machine,
        "sets": [name for name, _ in jobs],
        "cache_reset": False,
        "environment": {name: os.environ[name] for name in (
            "ERP_BUILD_DIR", "CUDA_VISIBLE_DEVICES", "XLA_FLAGS", "XLA_PYTHON_CLIENT_PREALLOCATE", "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS") if name in os.environ},
        "execution_order": [],
        "measurements": [],
    }

    def record(name, method, **details):
        reports["execution_order"].append(name)
        entry = {
            "name": name,
            "method": method,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "cache_before": cache_snapshot(),
            **details,
        }
        reports["measurements"].append(entry)
        return entry

    summary_path = output_dir / "summary.json"
    reused = matches_official_summary(summary_path, jobs)
    reports["official_summary"] = {"path": str(summary_path), "reused": reused}

    try:
        if not reused:
            official = record("official", "run_eval.py times each set from process start to exit")
            summary_path = run_official(sets_dir, output_dir, jobs, only)
            official["summary_json"] = str(summary_path)
            official["limit_s"] = json.loads(summary_path.read_text())["limit_s"]
            official["cache_after"] = cache_snapshot()

        profile = record("profiling", "A fresh worker calls make_erp() directly and synchronizes stage boundaries",
                         memory_sample_interval_s=SAMPLE_INTERVAL)
        elapsed, failed_sets = run_profile(jobs, output_dir)
        profile["wall_time_s"] = elapsed
        profile["failed_sets"] = failed_sets
        profile["cache_after"] = cache_snapshot()
        save_summary_plot(summary_path, output_dir / "plot" / "summary.png")
        if failed_sets:
            raise SystemExit(f"Profiling failed for {', '.join(failed_sets)}. All three plots were saved.")
    finally:
        (output_dir / "measurement_conditions.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
