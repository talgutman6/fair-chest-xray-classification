"""
push.py - prepare (and, with --push, start) one Kaggle GPU batch.

It writes kaggle/build/<name>/ with kernel-metadata.json and a copy of kaggle_entry.py that has the
git ref and the run_batch.py arguments filled in. Without --push nothing is sent to Kaggle, so the
folder can be checked first. The batch arguments are validated with run_batch.py's own parser.

Examples:
  # the 10 DenseNet baseline runs (5 ratios x 2 seeds), from branch main
  python kaggle/push.py --user <kaggle-username> --name baseline-densenet121
  python kaggle/push.py --user <kaggle-username> --name baseline-densenet121 --push

  # a method from your branch, only some ratios
  python kaggle/push.py --user <u> --name dro-densenet121 --ref loss-methods -- \
      --method group_dro --method-args '{"eta": 0.01}' --ratios f10 f05

Everything after "--" goes to kaggle/run_batch.py (see its --help).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_batch  # noqa: E402

DEFAULT_DATASET = "talgutman6/nih-cxr14-224"


def kaggle_exe():
    exe = shutil.which("kaggle")
    if exe:
        return exe
    venv = os.path.join(os.path.dirname(HERE), ".venv", "Scripts" if os.name == "nt" else "bin", "kaggle")
    for cand in (venv, venv + ".exe"):
        if os.path.exists(cand):
            return cand
    sys.exit("kaggle CLI not found: pip install kaggle")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    batch_args = []
    if "--" in argv:
        k = argv.index("--")
        argv, batch_args = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", required=True, help="your Kaggle username (owner of the notebook)")
    ap.add_argument("--name", required=True, help="notebook slug: lowercase letters, digits and dashes")
    ap.add_argument("--ref", default="main", help="git branch, tag or commit to run (must be pushed to GitHub)")
    ap.add_argument("--dataset", default=DEFAULT_DATASET, help="the Kaggle dataset with the 224x224 images")
    ap.add_argument("--accelerator", default="NvidiaTeslaT4")
    ap.add_argument("--push", action="store_true", help="really start the run on Kaggle (default: only build)")
    a = ap.parse_args(argv)

    if not all(c.islower() or c.isdigit() or c == "-" for c in a.name) or not 5 <= len(a.name) <= 50:
        sys.exit("--name: 5-50 characters, lowercase letters, digits and dashes only")
    run_batch.build_parser().parse_args(batch_args)          # typos fail here, not on Kaggle

    build = os.path.join(HERE, "build", a.name)
    os.makedirs(build, exist_ok=True)
    with open(os.path.join(HERE, "kaggle_entry.py")) as f:
        code = f.read()
    for old, new in (('REF = "main"', f"REF = {json.dumps(a.ref)}"),
                     ("BATCH_ARGS = []", f"BATCH_ARGS = {json.dumps(batch_args)}")):
        if code.count(old) != 1:
            sys.exit(f"kaggle_entry.py: expected one line {old!r}")
        code = code.replace(old, new)
    with open(os.path.join(build, "kaggle_entry.py"), "w", newline="\n") as f:
        f.write(code)
    meta = {"id": f"{a.user}/{a.name}", "title": a.name, "code_file": "kaggle_entry.py",
            "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": True, "enable_internet": True, "machine_shape": a.accelerator,
            "dataset_sources": [a.dataset], "competition_sources": [], "kernel_sources": [], "model_sources": []}
    with open(os.path.join(build, "kernel-metadata.json"), "w", newline="\n") as f:
        json.dump(meta, f, indent=2)
    print(f"built {build}\n  notebook {meta['id']} | code @ {a.ref} | data {a.dataset} | {a.accelerator}\n"
          f"  run_batch.py {' '.join(batch_args) or '(defaults: 5 ratios x seeds 0 1, densenet121 baseline)'}")

    if not a.push:
        print("not pushed (add --push to start it on Kaggle)")
        return 0
    cmd = [kaggle_exe(), "kernels", "push", "-p", build, "--accelerator", a.accelerator]
    print("$ " + " ".join(cmd), flush=True)
    rc = subprocess.run(cmd).returncode
    if rc == 0:
        print(f"started. Check:  kaggle kernels status {meta['id']}\n"
              f"Results:        python kaggle/fetch.py {meta['id']}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
