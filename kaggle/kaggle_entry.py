"""
kaggle_entry.py - the script a Kaggle GPU session runs. Do not push this file by hand:
kaggle/push.py copies it into kaggle/build/<name>/ with REF and BATCH_ARGS filled in.

What it does:
  1. clones the GitHub repo at REF (a branch, tag or commit) into local scratch space;
  2. installs timm only if the Kaggle image lacks it (never the pinned requirements.txt);
  3. runs kaggle/run_batch.py with BATCH_ARGS: the image cache goes to scratch space, the results
     to /kaggle/working/outputs (saved as the notebook's output), plus one zip of them.

Local test: set ENTRY_REPO_DIR (use this checkout, no clone), ENTRY_WORK and ENTRY_TMP (folders
standing in for /kaggle/working and the scratch space).
"""
import json
import os
import subprocess
import sys

REPO_URL = "https://github.com/talgutman6/fair-chest-xray-classification.git"
REF = "main"
BATCH_ARGS = []

WORK = os.environ.get("ENTRY_WORK", "/kaggle/working")
TMP = os.environ.get("ENTRY_TMP", "/kaggle/tmp" if os.path.isdir("/kaggle/tmp") else "/tmp")


def sh(cmd, **kw):
    print("$ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=True, **kw)


def main():
    try:
        sh(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    except (OSError, subprocess.CalledProcessError):
        print("no GPU visible", flush=True)
        if not os.environ.get("ENTRY_REPO_DIR"):     # on Kaggle: never train for hours on the CPU
            sys.exit("STOP: the session has no GPU. Is the Kaggle account phone-verified, and was the "
                     "notebook pushed with an accelerator (kaggle/push.py does this)?")

    repo = os.environ.get("ENTRY_REPO_DIR")
    if not repo:
        repo = os.path.join(TMP, "repo")
        if not os.path.isdir(repo):
            sh(["git", "clone", "--quiet", REPO_URL, repo])
        sh(["git", "-C", repo, "checkout", "--quiet", REF])
    commit = subprocess.check_output(["git", "-C", repo, "rev-parse", "--short", "HEAD"], text=True).strip()
    print(f"code: {REPO_URL} @ {REF} ({commit})", flush=True)

    try:
        import timm  # noqa: F401
    except ImportError:
        sh([sys.executable, "-m", "pip", "install", "--quiet", "timm"])

    out = os.path.join(WORK, "outputs")
    args = ["--out", out, "--cache-dir", os.path.join(TMP, "cache"), "--zip", os.path.join(WORK, "outputs.zip")]
    with open(os.path.join(WORK, "batch_request.json"), "w") as f:
        json.dump({"repo": REPO_URL, "ref": REF, "commit": commit, "batch_args": BATCH_ARGS}, f, indent=2)
    rc = subprocess.run([sys.executable, os.path.join(repo, "kaggle", "run_batch.py"), *args, *BATCH_ARGS]).returncode
    sys.exit(rc)


if __name__ == "__main__":
    main()
