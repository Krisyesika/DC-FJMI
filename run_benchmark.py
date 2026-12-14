#!/usr/bin/env python3
"""Run the DC-FJMI benchmark: feature selectors x classifiers x datasets x outer folds.

Phase "core":     11 feature selectors + DC-FJMI-OvR + DC-FJMI-CorrPool (native and matched budgets).
Phase "ablation": adds the ablation variants A0, A1, A2 and DC-FJMI-uniform.

Every cell is written atomically as a JSON file below --run-dir, so an interrupted run
resumes from the last finished cell when the same command is started again.

Example
    python run_benchmark.py --phase core --datasets Wine Glass --run-dir runs/core
"""
import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import platform
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"          # one BLAS/OpenMP thread per worker process

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.join(HERE, "src")
sys.path.insert(0, CODE_DIR)
os.environ["PYTHONPATH"] = CODE_DIR + os.pathsep + os.environ.get("PYTHONPATH", "")

DATASETS = ["Glass", "Wine", "Vehicle", "Yeast", "SteelPlates", "GasSensor", "Ecoli", "Dermatology",
            "Libras", "DryBean", "Waveform", "Satimage", "Optical", "SRBCT", "lung"]
ABLATION_ONLY = ["A0", "A1", "A2", "DC-FJMI-uniform"]
LOCKED = {"python": "3.13.5", "numpy": "2.3.5", "scipy": "1.17.0", "sklearn": "1.8.0", "pandas": "2.2.3"}
EXPECTED_SHA256 = {'Wine': 'df18dc1b7cf120cfe469762c122e865218fb6e5179986df030916d16cc0a0470', 'Glass': 'eab3e54166c2ab0dc8f892f62d8e1d8dbae88daf5c3365a7c65cce4af25b4dd9', 'Ecoli': '2a7c988e5d01af3e90d8df72155ee7d753e2031c607299f07fc550a1177e31ae', 'Dermatology': '95f4215b85be73889afb0997320933b748b698cbb43d1cb258757a282ee7849a', 'Vehicle': '918f54d80b457050e02ffcd6281a499ab52d1ad7bf8b784e83e2d37fd1073fb1', 'Yeast': '58f676247f758e393ae3460abbd50ff2a6b6812052677415cefa9ece9fe0abfa', 'Libras': 'ea474e234000d58ef0e39d5b526b48c1b98acb739a52143761610ecdcab1216f', 'Waveform': '04990561ba150d64ac581a35006b89bd3c2f0372ad18730b81302c2b395361be', 'Optical': '284cd5facd0501355f93fe4ec397d71b179ed126166fca7aea0caf1862778a61', 'DryBean': '5efa70ae31cd854c7b3c0c1d5cf6b20455a55d5fbf4890819244adaeaafbc294', 'SteelPlates': '117ae004086301dc8453f9a9536690c938371577a715a6ff19ecf46ca7b5ccba', 'GasSensor': 'b04262ef53ec932dd225bab38d75c6de2f7ef2d1dd8ca020143e99118cb00852', 'Satimage': 'd658844b77465412d7f13387d32118a9dd541aad5d7da754927874540efc3469', 'SRBCT': 'd4e898aeb6338405bb9d6387b064b76cf7a0dae0e961045376accf345a60a1a9', 'lung': 'd09513c52f51fc103c97b7022e4b99c855d141cde3bb582969495ca7aae44d7b'}


def total_ram_bytes():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        pass
    try:
        import ctypes

        class MemStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
        s = MemStatus()
        s.dwLength = ctypes.sizeof(MemStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return int(s.ullTotalPhys)
    except Exception:
        return 32 * 2 ** 30


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["core", "ablation"], default="core")
    ap.add_argument("--datasets", nargs="*", default=None, help="subset of datasets (default: all 15)")
    ap.add_argument("--methods", nargs="*", default=None, help="subset of methods (quick tests only)")
    ap.add_argument("--run-dir", default="runs/core", help="output folder (created if missing)")
    ap.add_argument("--local-dataset-dir", default="dataset", help="folder with locally stored dataset files")
    ap.add_argument("--workers", type=int, default=None, help="default: logical CPUs - 2, limited by RAM")
    ap.add_argument("--allow-version-mismatch", action="store_true",
                    help="run with package versions other than the locked ones")
    args = ap.parse_args()

    import numpy, scipy, sklearn, pandas
    found = {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
             "sklearn": sklearn.__version__, "pandas": pandas.__version__}
    bad = {k: (found[k], LOCKED[k]) for k in LOCKED if found[k] != LOCKED[k]}
    print("versions:", found)
    missing = [m for m in ("ucimlrepo", "openpyxl", "psutil") if importlib.util.find_spec(m) is None]
    if missing:
        raise SystemExit(f"Missing packages {missing}: pip install -r requirements.txt")
    if bad and not args.allow_version_mismatch:
        raise SystemExit(f"Version mismatch (found, locked): {bad}. See requirements.txt.")

    run_dir = os.path.abspath(args.run_dir)
    os.makedirs(run_dir, exist_ok=True)

    import runner as R
    import driver as D
    import prep_data as P
    import aggregate as A

    code_hash = {f: hashlib.sha256(open(os.path.join(CODE_DIR, f), "rb").read()).hexdigest()
                 for f in sorted(os.listdir(CODE_DIR)) if f.endswith(".py")}
    code_sha = hashlib.sha256(json.dumps(code_hash, sort_keys=True).encode()).hexdigest()
    info = R.environment_info()
    info.update(code_sha256=code_hash, code_sha256_all=code_sha, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(os.path.join(run_dir, f"environment_{time.strftime('%Y%m%d-%H%M%S')}.json"), "w") as f:
        json.dump(info, f, indent=1)

    datasets = args.datasets or DATASETS
    unknown = [d for d in datasets if d not in DATASETS]
    if unknown:
        raise SystemExit(f"Unknown datasets: {unknown}")
    if args.phase == "core":
        D.METHOD_ORDER[:] = [m for m in D.METHOD_ORDER if m not in ABLATION_ONLY]
    if args.methods:
        D.METHOD_ORDER[:] = [m for m in D.METHOD_ORDER if m in args.methods]
    print("datasets:", datasets)
    print("methods:", D.METHOD_ORDER)

    man = P.prepare(datasets, os.path.join(run_dir, "data"), os.path.join(run_dir, "download_cache"),
                    args.local_dataset_dir)
    diff = {d: man[d]["sha256"][:12] for d in datasets if man[d]["sha256"] != EXPECTED_SHA256.get(d)}
    if diff:
        raise SystemExit(f"STOP: dataset SHA-256 differs from the reference for {diff}. Nothing was computed.")
    print("All dataset SHA-256 values match the reference manifest.")

    ram = total_ram_bytes()
    ncpu = os.cpu_count() or 4
    workers = args.workers or max(1, min(ncpu - 2, int(ram * 0.75 // (1.5 * 2 ** 30))))
    cache_bytes = int(min(2 * 2 ** 30, max(2 ** 28, ram * 0.30 / workers)))
    print(f"RAM {ram / 2 ** 30:.1f} GB, logical CPUs {ncpu}, workers {workers}, "
          f"relation cache per worker {cache_bytes / 2 ** 30:.2f} GB")

    D.verify_existing(run_dir, D.build_tasks(datasets), code_sha, {d: man[d]["sha256"] for d in datasets})
    done, total, status = D.run_all(run_dir, datasets, workers, cache_bytes, report_every_s=600,
                                    code_hash=code_sha, host=None, shared_run_dirs=[])
    print(done, "/", total, status)
    run_status = D.final_status(run_dir, D.build_tasks(datasets), code_sha)
    if run_status["status"] != "COMPLETE":
        raise SystemExit(f"INCOMPLETE: {run_status['n_missing_cells']} cells missing, "
                         f"{len(run_status['unresolved_error_files'])} unresolved ERROR files. "
                         "Run the same command again to retry; see RUN_STATUS.json.")
    A.write(run_dir)


if __name__ == "__main__":
    main()
