"""
fetch.py - download the results of a finished Kaggle batch and unpack them into outputs/.

  python kaggle/fetch.py <user>/<notebook>             # latest version
  python kaggle/fetch.py <user>/<notebook>/<version>   # a given version

Downloads only outputs.zip, batch_request.json and the session log (not every file one by one),
then unzips into --dest (default: outputs/ of this repo, next to your local runs). Existing files
of the same runs are replaced; other runs are left alone.
"""
import argparse
import os
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from push import kaggle_exe  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kernel", help="<user>/<notebook>[/<version>]")
    ap.add_argument("--dest", default=REPO, help="folder that receives outputs/ (default: the repo)")
    ap.add_argument("--download-dir", default=None, help="where the raw download goes (default: kaggle/downloads/...)")
    a = ap.parse_args(argv)

    dl = a.download_dir or os.path.join(HERE, "downloads", a.kernel.replace("/", "__"))
    os.makedirs(dl, exist_ok=True)
    cmd = [kaggle_exe(), "kernels", "output", a.kernel, "-p", dl, "-o",
           "--file-pattern", r"(outputs\.zip|batch_request\.json|.*\.log)$"]
    print("$ " + " ".join(cmd), flush=True)
    if subprocess.run(cmd).returncode != 0:
        return 1
    z = os.path.join(dl, "outputs.zip")
    if not os.path.exists(z):
        print(f"no outputs.zip in {dl}: the batch may still be running, or it failed (see the .log there)")
        return 1
    with zipfile.ZipFile(z) as f:
        f.extractall(a.dest)
        runs = sorted({os.path.dirname(n) for n in f.namelist() if n.endswith("metrics.json")})
    print(f"unpacked {len(runs)} finished runs into {os.path.join(a.dest, 'outputs')}:")
    for r in runs:
        print("  " + r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
