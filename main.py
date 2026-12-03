import argparse
from contextlib import contextmanager
import ctypes
from functools import wraps
from math import isfinite, nan
from multiprocessing import get_context
from pathlib import Path
import sys
import tempfile
from time import perf_counter

sys.dont_write_bytecode = True

BASE = Path(__file__).resolve().parent
INPUT_DIR = BASE / "panos"
OUTPUT_DIR = BASE / "results"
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


class GpuMemory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


@contextmanager
def gpu_memory_reader():
    try:
        nvml = ctypes.CDLL("libnvidia-ml.so.1")
    except OSError:
        yield None
        return

    if nvml.nvmlInit_v2() != 0:
        yield None
        return

    try:
        count = ctypes.c_uint()
        handles = []
        if nvml.nvmlDeviceGetCount_v2(ctypes.byref(count)) == 0:
            for index in range(count.value):
                handle = ctypes.c_void_p()
                if nvml.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(handle)) == 0:
                    handles.append(handle)

        def read():
            used = []
            memory = GpuMemory()
            for handle in handles:
                if nvml.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)) == 0:
                    used.append(memory.used)
            return sum(used) / 1024**2 if used else nan

        yield read if handles else None
    finally:
        nvml.nvmlShutdown()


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

    from main import main as reconstruct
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
        sys.argv = [str(BASE / "main.py"), "--images", str(images), "--out", str(output)]
        reconstruct()
        mark(None)
        connection.send(durations)


def sample_reconstruction(images, output):
    context = get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    with receiver, sender, gpu_memory_reader() as gpu_memory:
        read_gpu = gpu_memory or (lambda: nan)
        samples = [(0., system_memory_mib(), 0., read_gpu())]
        process = context.Process(target=profile_reconstruction, args=(images, output, sender))
        start = perf_counter()
        process.start()
        sender.close()
        status_path = Path("/proc") / str(process.pid) / "status"
        while process.exitcode is None:
            elapsed = perf_counter() - start
            samples.append((elapsed, system_memory_mib(), resident_memory_mib(status_path), read_gpu()))
            process.join(SAMPLE_INTERVAL)
        status = process.exitcode
        process.close()
        durations = receiver.recv() if status == 0 else {}

    return samples, durations, status


def save_memory_plot(samples, output_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times, system, process, gpu = zip(*samples)
    measurements = [
        ("System RAM in use", system, "#38699a"),
        ("Reconstruction process RSS", process, "#38866f"),
        ("NVIDIA device memory in use", gpu, "#8059aa"),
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
    axes[-1, 0].set_xlabel("Elapsed time (s)")

    save_figure(fig, output_path)


def save_timing_plot(durations, output_path):
    import matplotlib.pyplot as plt

    rows = [(stage, durations[stage]) for stage in TIMING_STAGES.values() if stage in durations]
    stages, seconds = zip(*rows)
    total = sum(seconds)
    fig, (chart, table_axis) = plt.subplots(1, 2, figsize=(14, max(4, .36 * (len(rows) + 3))),
                                            width_ratios=(1.05, 1), layout="constrained")

    bars = chart.barh(range(len(rows)), seconds, color="#38699a")
    chart.set(yticks=range(len(rows)), yticklabels=stages, xlabel="Wall time (s)",
              title="Reconstruction stages", xlim=(0, max(seconds) * 1.20))
    chart.invert_yaxis()
    chart.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
    chart.set_axisbelow(True)
    chart.grid(axis="x", alpha=.2)
    chart.spines[["right", "top"]].set_visible(False)

    table_axis.set_axis_off()
    cells = [[stage, f"{duration:.3f}", f"{100 * duration / total:.1f}%"] for stage, duration in rows]
    cells.append(["Total reconstruction", f"{total:.3f}", "100%"])
    table = table_axis.table(cellText=cells, colLabels=["Stage", "Seconds", "Share"],
                             colWidths=[.60, .20, .20], cellLoc="right", bbox=(0, .055, 1, .90))
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        if column == 0:
            cell.get_text().set_ha("left")
        if row in (0, len(cells)):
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

def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--images", type=Path, default=INPUT_DIR)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    batch = any((path / "public" / "images").is_dir() for path in args.images.iterdir())
    output_is_dir = batch or args.out.resolve() == OUTPUT_DIR or args.out.is_dir()
    plot_dir = args.out if output_is_dir else args.out.parent
    prefix = "" if output_is_dir else f"{args.out.stem}_"
    samples, durations, status = sample_reconstruction(args.images, args.out)
    save_memory_plot(samples, plot_dir / f"{prefix}memory.png")
    if status:
        raise SystemExit(status if status > 0 else 128 - status)
    save_timing_plot(durations, plot_dir / f"{prefix}timing.png")


if __name__ == "__main__":
    main()
