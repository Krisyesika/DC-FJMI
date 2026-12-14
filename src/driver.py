"""Task scheduling, resumption and completion checks for a benchmark run."""

import os, json, time, glob, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
import runner as R

TERMINAL = {"OK", "INFEASIBLE", "ERROR_CALIB_INFEASIBLE"}  # final cell statuses

METHOD_ORDER = ["MI", "ReliefF", "RF-Imp", "JMI", "mRMR", "CMIM", "CIFE", "FJMI", "FJMIUR", "FJMIIV",
                "DC-FJMI", "DC-FJMI-OvR", "DC-FJMI-CorrPool", "A2", "DC-FJMI-uniform", "A0", "A1"]


def log(root, msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(os.path.join(root, "run_log.txt"), "a") as f:
        f.write(line + "\n")


def build_tasks(datasets, methods=METHOD_ORDER):
    return [(m, ds, fi) for ds in datasets for m in methods for fi in range(5)]


def count_cells(root, tasks):
    R.CFG["root"] = root
    tot = done = 0
    st = {}
    for m, ds, fi in tasks:
        for c, a, k in R.task_cells(m, ds, fi):
            tot += 1
            p = R.cell_path(m, ds, fi, c, a, k)
            if os.path.exists(p):
                done += 1
                s = json.load(open(p))["status"]; st[s] = st.get(s, 0) + 1
    return done, tot, st


def verify_existing(root, all_tasks, code_hash, data_sha):
    """Check finished cells before resuming.

    Every finished cell must carry the current code hash and data hash. Any
    mismatch stops the run before anything is computed.
    """
    R.CFG["root"] = root
    bad = []
    for m, ds, fi in all_tasks:
        for c, a, k in R.task_cells(m, ds, fi):
            p = R.cell_path(m, ds, fi, c, a, k)
            if os.path.exists(p):
                r = json.load(open(p))
                if r.get("code_sha256") != code_hash or r.get("data_sha256") != data_sha[ds]:
                    bad.append(os.path.relpath(p, root))
    if bad:
        raise RuntimeError(f"{len(bad)} finished cells were produced by a different code or data hash "
                           f"(e.g. {bad[:3]}). Do not mix versions.")
    return True


def claimed_elsewhere(other_dirs, t):
    m, ds, fi = t
    for od in other_dirs or []:
        if os.path.exists(os.path.join(od, "claims", f"{m}__{ds}__f{fi}.json")):
            return True
    return False


def run_all(root, datasets, workers, cache_bytes, report_every_s=600, code_hash=None, host=None,
            shared_run_dirs=None):
    """Run every unfinished task.

    If a worker process dies (for example, out of memory), the pool is
    restarted with the unfinished tasks and half the workers. The run stops
    with a message if a crash happens with one worker, or twice in a row
    without a finished cell. Cells are never marked RESOURCE_GUARD
    automatically.
    """
    R.CFG["root"] = root
    all_tasks = build_tasks(datasets)
    tasks = [t for t in all_tasks if not R.task_done(*t)]
    skipped = [t for t in tasks if claimed_elsewhere(shared_run_dirs, t)]
    tasks = [t for t in tasks if t not in skipped]
    if skipped:
        log(root, f"{len(skipped)} unfinished tasks skipped: already claimed in another run folder")
    log(root, f"start: {len(tasks)} unfinished tasks of {len(all_tasks)}, workers={workers}, cache/worker={cache_bytes/1e9:.2f} GB")
    t_start = time.time()
    nw = workers
    last_crash_done = None
    while tasks:
        ctx = mp.get_context("spawn")
        try:
            with ProcessPoolExecutor(max_workers=nw, mp_context=ctx) as ex:
                cb = int(cache_bytes * workers / nw)
                futs = {ex.submit(R.run_task, m, ds, fi, root, cb, code_hash, host): (m, ds, fi) for m, ds, fi in tasks}
                last = time.time()
                for f in as_completed(futs):
                    t = futs[f]
                    try:
                        f.result()
                    except BrokenProcessPool:
                        raise
                    except Exception as e:
                        log(root, f"task error {t}: {e!r}")
                    if time.time() - last > report_every_s:
                        d, n, st = count_cells(root, all_tasks)
                        log(root, f"progress: {d}/{n} cells ({100*d/n:.1f}%), status {st}, elapsed {(time.time()-t_start)/3600:.2f} h")
                        last = time.time()
            tasks = []
        except BrokenProcessPool:
            d, n, st = count_cells(root, all_tasks)
            tasks = [t for t in all_tasks if not R.task_done(*t) and not claimed_elsewhere(shared_run_dirs, t)]
            hb = []
            for p in glob.glob(os.path.join(root, "heartbeat", "*.json")):
                try: hb.append(json.load(open(p)))
                except Exception: pass
            log(root, f"WORKER CRASH (workers={nw}); finished cells so far {d}/{n}; last heartbeats: "
                      + json.dumps(sorted(hb, key=lambda h: h.get('t', ''))[-nw:]))
            if nw == 1 or last_crash_done == d:
                log(root, "STOP: repeated crash. Inspect run_log.txt. Running the driver again resumes from here.")
                raise RuntimeError("Run stopped after repeated worker crash (see run_log.txt)")
            last_crash_done = d
            nw = max(1, nw // 2)
            log(root, f"restarting with {nw} workers and {len(tasks)} unfinished tasks")
    d, n, st = count_cells(root, all_tasks)
    log(root, f"finished: {d}/{n} cells, status {st}, elapsed {(time.time()-t_start)/3600:.2f} h")
    errs = glob.glob(os.path.join(root, "errors", "**", "*.json"), recursive=True)
    pend = [t for t in all_tasks if not R.task_done(*t)]
    if pend:
        log(root, f"{len(pend)} tasks still have unfinished (ERROR) cells; they are retried on the next Run All. error files: {len(errs)}")
    return d, n, st


def final_status(root, all_tasks, code_hash=None):
    """Write RUN_STATUS.json.

    The status is COMPLETE only when every cell of every task has a final
    status (OK, INFEASIBLE, ERROR_CALIB_INFEASIBLE or an explicit
    RESOURCE_GUARD) and no ERROR file is left without a result. Otherwise it
    is INCOMPLETE and lists the missing cells. A manifest of cell statuses is
    written as well.
    """
    R.CFG["root"] = root
    missing, invalid, manifest = [], [], {}
    for m, ds, fi in all_tasks:
        for c, a, k in R.task_cells(m, ds, fi):
            p = R.cell_path(m, ds, fi, c, a, k)
            arm = "native" if a == "N" else f"k{k}"
            if os.path.exists(p):
                try:
                    rr = json.load(open(p)); s = rr.get("status")
                except Exception:
                    rr, s = {}, "UNREADABLE"
                # only final statuses count; RESOURCE_GUARD only when set explicitly
                # with write_resource_guard (author_decision = True)
                if not (s in TERMINAL or (s == "RESOURCE_GUARD" and rr.get("author_decision") is True)):
                    invalid.append({"cell": os.path.relpath(p, root), "status": s})
            else:
                s = "MISSING"; missing.append(os.path.relpath(p, root))
            key = f"{m}|{arm}|{ds}|f{fi}"
            manifest.setdefault(key, {})
            manifest[key][s] = manifest[key].get(s, 0) + 1
    errs = [os.path.relpath(e, root) for e in glob.glob(os.path.join(root, "errors", "**", "*.json"), recursive=True)]
    unresolved = []
    for e in errs:
        rel = os.path.relpath(e, os.path.join(root, "errors"))
        if not os.path.exists(os.path.join(root, "results", rel)):
            unresolved.append(e)
    status = "COMPLETE" if not missing and not unresolved and not invalid else "INCOMPLETE"
    out = {"status": status, "written": time.strftime("%Y-%m-%d %H:%M:%S"), "code_sha256": code_hash,
           "n_tasks": len(all_tasks), "n_missing_cells": len(missing), "missing_cells": missing,
           "unresolved_error_files": unresolved,
           "n_invalid_status_cells": len(invalid), "invalid_status_cells": invalid, "cells_by_method_arm_dataset_fold": manifest}
    R.atomic_json(os.path.join(root, "RUN_STATUS.json"), out)
    log(root, f"RUN STATUS: {status} (missing cells {len(missing)}, unresolved error files {len(unresolved)}, "
              f"cells with non-terminal status {len(invalid)})")
    return out


def write_resource_guard(root, m, ds, fi):
    R.CFG["root"] = root
    for c, a, k in R.task_cells(m, ds, fi):
        p = R.cell_path(m, ds, fi, c, a, k)
        if not os.path.exists(p):
            R.atomic_json(p, {"method": m, "dataset": ds, "fold": fi, "classifier": c,
                              "arm": "native" if a == "N" else "matched", "k_requested": k,
                              "status": "RESOURCE_GUARD", "author_decision": True,
                              "reason": "worker process died twice in parallel and once alone (memory)",
                              "code_version": R.CODE_VERSION})