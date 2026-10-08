"""Compare retained/candidate CPU or Vulkan batches and EXR pixel errors on Linux.

Defaults to lossless float PIZ. Requires Python OpenEXR and numpy; writes all
reports/images to --output-dir. Error limits default to exact equality; specify
all three limits when intentionally changing arithmetic precision.
Inputs, executables and outputs stay outside Git. Vulkan CPU fallback is rejected.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

import numpy as np
import OpenEXR


def seconds(value):
    return float(value[:-2]) / 1000 if value.endswith("ms") else float(value[:-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--algorithms", nargs="+", default=["gdwi", "ari2"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--backend", choices=["cpu", "vulkan"], default="vulkan")
    parser.add_argument("--timeout", type=float, default=300, help="Seconds allowed per batch")
    parser.add_argument("--memory-limit", default="16GiB")
    parser.add_argument("--compression", choices=["piz", "dwaa", "zip", "zips"], default="piz")
    parser.add_argument("--sample-type", choices=["float", "half"], default="float")
    parser.add_argument("--max-absolute-error", type=float, default=0.)
    parser.add_argument("--max-scaled-error", type=float, default=0., help="Maximum |delta| / max(1, |reference|)")
    parser.add_argument("--max-rms-error", type=float, default=0.)
    parser.add_argument("--gpu-precision", choices=["float32", "float64", "half"], default="float32")
    parser.add_argument("inputs", type=Path, nargs="+")
    args = parser.parse_args()
    if min(args.max_absolute_error, args.max_scaled_error, args.max_rms_error) < 0:
        parser.error("error tolerances must be nonnegative")
    if args.repeats < 1 or len(args.inputs) < 2:
        parser.error("use positive repeats and at least two input frames")
    if len({path.stem for path in args.inputs}) != len(args.inputs):
        parser.error("input stems must be unique")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    binaries = {name: path.resolve() for name, path in [("baseline", args.baseline), ("candidate", args.candidate)]}
    report = {
        "binaries": {name: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for name, path in binaries.items()},
        "inputs": [str(path.resolve()) for path in args.inputs],
        "error_limits": {"absolute": args.max_absolute_error, "scaled": args.max_scaled_error, "rms": args.max_rms_error},
        "records": [], "comparisons": [], "medians": {},
    }

    def save():
        temporary = output / "results.json.tmp"
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(output / "results.json")

    variants = [("baseline-8", "baseline", 8), ("candidate-1", "candidate", 1), ("candidate-8", "candidate", 8)]
    for algorithm in args.algorithms:
        for repeat in range(args.repeats):
            # Rotate process order so startup and thermal effects do not always
            # favor the same implementation. Each run processes the same inputs.
            order = variants[repeat % 3:] + variants[:repeat % 3]
            for variant, binary, inflight in order:
                folder = output / f"{algorithm}-{variant}"
                folder.mkdir(exist_ok=True)
                log = output / f"{algorithm}-{variant}-round{repeat + 1}.log"
                command = [str(binaries[binary]), *map(lambda path: str(path.resolve()), args.inputs), "-o", str(folder),
                           "--backend", args.backend, "--algorithm", algorithm, "--gamut", "egamut2",
                           "--gpu-precision", args.gpu_precision, "--memory-limit", args.memory_limit,
                           "--max-inflight", str(inflight), "--threads", str(args.threads),
                           "--compression", args.compression, "--sample-type", args.sample_type, "--overwrite"]
                start = time.monotonic()
                with log.open("w") as stream:
                    process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
                    while True:
                        pid, status, usage = os.wait4(process.pid, os.WNOHANG)
                        if pid:
                            break
                        if time.monotonic() - start > args.timeout:
                            process.kill()
                            _, status, usage = os.wait4(process.pid, 0)
                            process.returncode = os.waitstatus_to_exitcode(status)
                            raise RuntimeError(f"batch timed out: {log}")
                        time.sleep(0.05)
                    process.returncode = os.waitstatus_to_exitcode(status)
                wall = time.monotonic() - start
                text = log.read_text()
                if process.returncode:
                    raise RuntimeError(f"batch failed: {log}\n{text}")
                adapter = re.search(r"Vulkan adapter: (.+)", text)
                peak = re.search(r"peak reserved ([\d.]+) MiB / (\d+) frames", text)
                budget = re.search(r"(\d+) MiB budget", text)
                timings = re.findall(r": decode ([\d.]+(?:ms|s)), demosaic ([\d.]+(?:ms|s)), color ([\d.]+(?:ms|s)), encode ([\d.]+(?:ms|s))", text)
                if (args.backend == "vulkan" and not adapter) or not peak or not budget or len(timings) != len(args.inputs):
                    raise RuntimeError(f"missing backend/batch evidence: {log}")
                if args.backend == "cpu" and "; cpu," not in text:
                    raise RuntimeError(f"missing CPU execution evidence: {log}")
                record = {"algorithm": algorithm, "variant": variant, "round": repeat + 1,
                          "command": command, "log": str(log), "backend": args.backend,
                          "adapter": adapter[1] if adapter else None,
                          "wall_seconds": wall, "peak_rss_mib": usage.ru_maxrss / 1024,
                          "peak_reserved_mib": float(peak[1]), "peak_inflight": int(peak[2]),
                          "stage_seconds": dict(zip(["decode", "demosaic", "color", "encode"], map(sum, zip(*[[seconds(v) for v in row] for row in timings]))))}
                if record["peak_inflight"] > inflight:
                    raise AssertionError("in-flight cap exceeded")
                if record["peak_reserved_mib"] > int(budget[1]):
                    raise AssertionError("memory reservation cap exceeded")
                report["records"].append(record)
                save()
                print(json.dumps({key: record[key] for key in ["algorithm", "variant", "round", "wall_seconds", "peak_rss_mib", "peak_reserved_mib", "peak_inflight"]}), flush=True)

        for path in args.inputs:
            name = path.stem + ".exr"
            reference = OpenEXR.File(str(output / f"{algorithm}-baseline-8" / name))
            a = reference.channels()["RGB"].pixels
            expected_type = np.float32 if args.sample_type == "float" else np.float16
            if a.dtype != expected_type or not np.isfinite(a).all():
                raise AssertionError(f"invalid reference pixels: {name}")
            for variant in ["candidate-1", "candidate-8"]:
                actual = OpenEXR.File(str(output / f"{algorithm}-{variant}" / name))
                b = actual.channels()["RGB"].pixels
                if b.shape != a.shape or b.dtype != expected_type or not np.isfinite(b).all():
                    raise AssertionError(f"invalid candidate pixels: {name}")
                maximum, scaled, squared = 0.0, 0.0, 0.0
                for row in range(0, len(a), 128):
                    delta = np.subtract(a[row:row + 128], b[row:row + 128], dtype=np.float64)
                    maximum = max(maximum, float(np.abs(delta).max()))
                    scaled = max(scaled, float((np.abs(delta) / np.maximum(1., np.abs(a[row:row + 128].astype(np.float64)))).max()))
                    squared += float(np.sum(delta * delta))
                for key in ["vkdemosaic/algorithm", "vkdemosaic/backend", "vkdemosaic/gamut", "vkdemosaic/output-transfer"]:
                    if reference.header()[key] != actual.header()[key]:
                        raise AssertionError(f"processing metadata mismatch: {name} {key}")
                report["comparisons"].append({"algorithm": algorithm, "variant": variant, "file": name,
                                              "shape": list(a.shape), "max_absolute": maximum, "max_scaled": scaled, "rms": (squared / a.size) ** 0.5})
                save()
                rms = (squared / a.size) ** 0.5
                if maximum > args.max_absolute_error or scaled > args.max_scaled_error or rms > args.max_rms_error:
                    raise AssertionError(f"pixel limits exceeded: {name}, max={maximum}, scaled={scaled}, RMS={rms}")
        report["medians"][algorithm] = {variant: statistics.median(record["wall_seconds"] for record in report["records"]
                                       if record["algorithm"] == algorithm and record["variant"] == variant) for variant, _, _ in variants}
        save()
        print(json.dumps({"algorithm": algorithm, "medians": report["medians"][algorithm]}), flush=True)


if __name__ == "__main__":
    main()
