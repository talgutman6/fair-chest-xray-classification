"""
run_batch.py - run a grid of trainings (ratios x seeds), spread over the available GPUs, and
evaluate each run as soon as it finishes. Made for a Kaggle session (2 x T4, 4 CPU cores), but it
runs the same way locally.

  - One training per GPU at a time: with 2 GPUs, two runs train in parallel. Kaggle charges the
    session, not the GPU, so this halves the quota a batch costs.
  - Restartable: a run whose folder already has metrics.json (and status "done") is skipped, so
    pushing the same batch again continues where it stopped.
  - Time budget: no new run starts if it would probably not finish within --budget-hours
    (estimated from the longest finished run), so the session ends cleanly before Kaggle's limit.
  - Optional image cache (src/image_cache.py): built once, shared by all runs.

Example (local, CPU, tiny):
  python kaggle/run_batch.py --ratios f43 f05 --seeds 0 --out outputs_test \
      --train-args "--limit-train 128 --limit-eval 256 --epochs 1 --max-steps 2"
"""
import argparse
import json
import os
import queue
import shlex
import subprocess
import sys
import threading
import time
import zipfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
RATIOS = ["f43", "f30", "f20", "f10", "f05"]


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ratios", nargs="+", default=RATIOS, choices=RATIOS + ["full"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--backbone", default="densenet121")
    ap.add_argument("--method", default="baseline")
    ap.add_argument("--method-args", default="{}", help="JSON, passed to train.py")
    ap.add_argument("--tag", default="")
    ap.add_argument("--img-dir", default=None, help="default: data/NIH/preproc_224x224, else searched in /kaggle/input")
    ap.add_argument("--splits", default=os.path.join(REPO, "splits"))
    ap.add_argument("--out", default=os.path.join(REPO, "outputs"))
    ap.add_argument("--cache-dir", default=None, help="build / use an image cache here (recommended on Kaggle)")
    ap.add_argument("--slots", type=int, default=None, help="parallel runs (default: number of GPUs, 1 on CPU)")
    ap.add_argument("--workers-per-run", type=int, default=None, help="DataLoader workers (default: CPUs / slots)")
    ap.add_argument("--budget-hours", type=float, default=11.0, help="start no run that would end after this")
    ap.add_argument("--first-run-hours", type=float, default=1.5, help="duration guess before any run finished")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--zip", default=None, help="zip the --out folder here at the end")
    ap.add_argument("--train-args", default="", help='extra train.py arguments, e.g. "--epochs 1" (debug)')
    return ap


def find_img_dir():
    local = os.path.join(REPO, "data", "NIH", "preproc_224x224")
    if os.path.isdir(local):
        return local
    for root, dirs, files in os.walk("/kaggle/input"):
        if "00000001_000.png" in files:
            return root
        if root.count(os.sep) > 6:
            dirs[:] = []
    sys.exit("image folder not found: pass --img-dir")


def run_dir(a, ratio, seed):
    name = a.method + (f"-{a.tag}" if a.tag else "")
    return os.path.join(a.out, a.backbone, name, ratio, f"seed{seed}")


def is_done(d):
    try:
        with open(os.path.join(d, "config.json")) as f:
            return json.load(f).get("status") == "done" and os.path.exists(os.path.join(d, "metrics.json"))
    except (OSError, ValueError):
        return False


def gpu_count():
    try:
        out = subprocess.check_output(["nvidia-smi", "-L"], text=True, stderr=subprocess.DEVNULL)
        return sum(1 for line in out.splitlines() if line.startswith("GPU"))
    except (OSError, subprocess.CalledProcessError):
        return 0


def csvs_for(a):
    files = [os.path.join(a.splits, "test.csv")]
    for s in a.seeds:
        for r in a.ratios:
            files += [os.path.join(a.splits, f"seed{s}", r, f"{part}.csv") for part in ("train", "val")]
    return files


def main(argv=None):
    a = build_parser().parse_args(argv)
    t_start = time.time()
    a.out = os.path.abspath(a.out)
    a.splits = os.path.abspath(a.splits)
    a.img_dir = os.path.abspath(a.img_dir or find_img_dir())
    n_gpu = gpu_count()
    slots = a.slots or max(1, n_gpu)
    cpus = os.cpu_count() or 1
    workers = a.workers_per_run if a.workers_per_run is not None else max(1, cpus // slots)
    log_dir = os.path.join(a.out, "_logs")
    os.makedirs(log_dir, exist_ok=True)
    print(f"batch: {a.backbone}/{a.method} ratios {a.ratios} seeds {a.seeds} | GPUs {n_gpu}, slots {slots}, "
          f"{workers} workers per run | images {a.img_dir}", flush=True)

    if a.cache_dir:
        sys.path.insert(0, SRC)
        from image_cache import build_cache, is_complete, names_from_csvs
        if is_complete(a.cache_dir):
            print(f"cache: using {a.cache_dir}", flush=True)
        else:
            build_cache(a.img_dir, a.cache_dir, names_from_csvs(csvs_for(a)))

    jobs = queue.Queue()
    status = {}
    for r in a.ratios:
        for s in a.seeds:
            d = run_dir(a, r, s)
            if is_done(d):
                status[(r, s)] = "done before"
            else:
                jobs.put((r, s))
                status[(r, s)] = "queued"
    print(f"{jobs.qsize()} runs to do, {sum(v == 'done before' for v in status.values())} already done", flush=True)

    durations, lock = [], threading.Lock()

    def worker(slot):
        env = dict(os.environ)
        if n_gpu:
            env["CUDA_VISIBLE_DEVICES"] = str(slot % n_gpu)
        else:
            env["OMP_NUM_THREADS"] = str(max(1, cpus // slots))
        while True:
            try:
                r, s = jobs.get_nowait()
            except queue.Empty:
                return
            with lock:
                guess = max(durations) if durations else a.first_run_hours * 3600
                if time.time() - t_start + guess > a.budget_hours * 3600:
                    status[(r, s)] = "skipped: time budget"
                    continue
                status[(r, s)] = f"running on slot {slot}"
            name = f"{a.backbone}_{a.method}{'-' + a.tag if a.tag else ''}_{r}_seed{s}"
            cmd = [sys.executable, os.path.join(SRC, "train.py"), "--ratio", r, "--seed", str(s),
                   "--backbone", a.backbone, "--method", a.method, "--method-args", a.method_args,
                   "--img-dir", a.img_dir, "--splits", a.splits, "--out", a.out, "--workers", str(workers)]
            if a.tag:
                cmd += ["--tag", a.tag]
            if a.cache_dir:
                cmd += ["--cache-dir", os.path.abspath(a.cache_dir)]
            cmd += shlex.split(a.train_args)
            t0 = time.time()
            print(f"[slot {slot}] start {name}", flush=True)
            with open(os.path.join(log_dir, name + ".log"), "w") as log:
                rc = subprocess.run(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
                if rc == 0:
                    rc = subprocess.run([sys.executable, os.path.join(SRC, "evaluate.py"), run_dir(a, r, s),
                                         "--bootstrap", str(a.bootstrap)],
                                        cwd=REPO, stdout=log, stderr=subprocess.STDOUT).returncode
            minutes = (time.time() - t0) / 60
            with lock:
                if rc == 0:
                    durations.append(time.time() - t0)
                    status[(r, s)] = f"done ({minutes:.0f} min)"
                else:
                    status[(r, s)] = f"FAILED (exit {rc}, see _logs/{name}.log)"
            print(f"[slot {slot}] {status[(r, s)]}: {name}", flush=True)

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(slots)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # one summary row per finished run of this batch (metrics.json already holds everything)
    sys.path.insert(0, SRC)
    import pandas as pd
    from evaluate import summary_row
    rows = []
    for (r, s), st in sorted(status.items()):
        mfile = os.path.join(run_dir(a, r, s), "metrics.json")
        if os.path.exists(mfile):
            with open(mfile) as f:
                rows.append(summary_row(json.load(f)))
    tag = f"{a.backbone}_{a.method}{'-' + a.tag if a.tag else ''}"
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(a.out, f"summary_{tag}.csv"), index=False)
    table = pd.DataFrame([{"ratio": r, "seed": s, "status": st} for (r, s), st in sorted(status.items())])
    table.to_csv(os.path.join(log_dir, f"batch_status_{tag}.csv"), index=False)
    print("\n" + table.to_string(index=False), flush=True)

    if a.zip:
        with zipfile.ZipFile(a.zip, "w", zipfile.ZIP_DEFLATED) as z:
            for root, _, files in os.walk(a.out):
                for fn in files:
                    p = os.path.join(root, fn)
                    z.write(p, os.path.relpath(p, os.path.dirname(a.out)))
        print(f"zip: {a.zip} ({os.path.getsize(a.zip) / 1e6:.0f} MB)", flush=True)
    print(f"batch finished in {(time.time() - t_start) / 60:.0f} min", flush=True)
    failed = [k for k, v in status.items() if v.startswith("FAILED")]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
