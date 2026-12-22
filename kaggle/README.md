# Running on Kaggle

Runs go to Kaggle as **batch jobs pushed from your own computer**. You never edit code in the Kaggle web
editor. The notebook clones this repo at the branch you choose, trains a grid of runs on the two T4 GPUs,
evaluates them and saves the results. You then download the results to your machine.

## What one account gets

These are reported figures; Kaggle doesn't publish exact limits. Check yours with `kaggle quota`.

| | |
|---|---|
| GPU | 2 × T4 (about 15 GB each) per session; the P100 is retired |
| Quota | about 30 GPU hours per week. A session is charged once, whatever number of GPUs it uses |
| Session | at most about 12 h; about 2 GPU sessions at the same time |
| CPU / RAM | 4 cores, 29 GB |
| Saved output | `/kaggle/working`, about 20 GB per notebook version |

## One-time setup (each of us)

1. Kaggle account, phone-verified (needed for GPU and internet).
2. Kaggle → Settings → API → Create New Token. Save it as `~/.kaggle/access_token`
   (on Windows: `C:\Users\<you>\.kaggle\access_token`).
3. In the repo's environment: `pip install kaggle`, then check with `kaggle config view`.
4. The images (one upload in total, by Tal): `python kaggle/upload_images.py --user <tal> --upload`.
   Tal then shares the dataset `talgutman6/nih-cxr14-224` with the others on its Kaggle page
   (Settings → Sharing). Nobody else uploads it.

## Running a batch

```bash
# 1. build the notebook folder and check what it will do (nothing is sent)
python kaggle/push.py --user <you> --name baseline-densenet121

# 2. start it on Kaggle
python kaggle/push.py --user <you> --name baseline-densenet121 --push

# 3. follow it
kaggle kernels status <you>/baseline-densenet121

# 4. when it is complete: download and unpack into outputs/
python kaggle/fetch.py <you>/baseline-densenet121
```

- The defaults are 5 ratios × seeds 0 and 1, DenseNet-121, baseline: **10 runs**. On 2 GPUs that's
  5 rounds of 2 runs in parallel.
- **Your own method:** push your branch to GitHub first. Then
  `python kaggle/push.py --user <you> --name dro-densenet121 --ref loss-methods -- --method group_dro --method-args '{"eta": 0.01}'`.
  Everything after `--` goes to `kaggle/run_batch.py` (see `python kaggle/run_batch.py --help`).
- **Tuning variants:** add `--tag <variant>` so each variant gets its own result folder.
- **Restartable:** finished runs are skipped. If a session stops early (time limit, error), push the
  same batch again and it continues with the missing runs.
- **Time budget:** no run starts after about 11 h if it couldn't finish in time (`--budget-hours`).

## What happens in the session

1. `kaggle_entry.py` clones the repo at `--ref` and installs `timm` if it's missing.
   It never installs `requirements.txt`; Kaggle's preinstalled PyTorch is used.
2. `run_batch.py` builds an **image cache**: the PNGs of the runs packed once into one array on local
   disk (about 4–6 GB). All runs read it from RAM instead of opening 100k small files over
   the network. The pixel values are identical; only the speed changes. It reads 64 files at a time
   (threads): Kaggle's input folder makes each file wait ~0.1 s, so 4 processes managed only ~50 images/s
   while 64 threads reach ~570 images/s, about 2–3 min for the 75k images of a 10-run batch
   (measured with `kaggle/read_speed_test.py`, a no-GPU notebook).
3. One training per GPU at a time. Each finished run is evaluated right away (`metrics.json` with
   bootstrap CIs).
4. At the end: `outputs/summary_<backbone>_<method>.csv` (one row per run), `outputs/_logs/`
   (one log per run, and the batch status), and `outputs.zip` with everything, for `fetch.py`.

## Rules

- Only run code that is pushed to GitHub. The notebook records the exact commit in `batch_request.json`
  and in each run's `config.json`.
- Don't change the shared settings in HYPERPARAMETERS.md for a method run.
- Tune method knobs on f10 validation only (see HYPERPARAMETERS.md, section D).
- Pushing a new version doesn't stop a running one; both would use quota.
- Results for the team: commit `outputs/summary_*.csv` copies to `results/`. Predictions, features and
  checkpoints stay out of git.

## Test locally first

`python tests/test_kaggle.py` runs the whole chain on this machine, on tiny splits (CPU, about 7 min):
the cache, 2 parallel runs, restart, building the notebook folder, and the entry script with local
folders instead of `/kaggle/...`. Nothing is sent to Kaggle.
