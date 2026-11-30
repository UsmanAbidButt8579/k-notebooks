# One-time setup (about 15 minutes), then it runs by itself

## 1. GitHub repository
1. On GitHub create a **new empty repository** `kaggle-notebooks` under your account.
2. Upload the contents of this folder (and your existing notebooks and data) to it.
   Keep the folders `.github/`, `scripts/`, `queue/`, `published/`.

## 2. Kaggle token (stored as a secret, never typed into a chat)
1. Kaggle -> your profile picture -> **Settings** -> **API** -> **Create New Token**. A file `kaggle.json` downloads.
2. In your GitHub repo: **Settings -> Secrets and variables -> Actions -> New repository secret**. Create two secrets:
   - `KAGGLE_USERNAME` = the `username` value in `kaggle.json` (usmanabidbutt8579)
   - `KAGGLE_KEY` = the `key` value in `kaggle.json`
3. Make sure your Kaggle account is **phone-verified** (Settings -> Phone verification). Publishing notebooks needs it.

## 3. Visibility (safe default)
The workflow publishes notebooks as **private** first. When you trust it, go to the repo
**Settings -> Secrets and variables -> Actions -> Variables -> New variable**
`KAGGLE_VISIBILITY` = `public`. After that every notebook is published publicly.

## 4. Test it once
GitHub repo -> **Actions** -> *Publish next notebook* -> **Run workflow**.
An empty queue prints "nothing to publish", which means the wiring works.

## 5. The daily flow
- Each day a new folder appears in `queue/` (notebook, data, `meta.json`; see `examples/meta.example.json`).
- Every morning at 07:30 UTC the workflow publishes the oldest queued folder to Kaggle, copies the notebook
  and data into `notebooks/` and `data/`, and moves the folder to `published/`.

## Things only you can decide
- The **licence** of each dataset (`license` in `meta.json`). The script refuses to publish without it.
  Valid Kaggle values include `CC0-1.0`, `CC-BY-SA-4.0`, `other`.
- Whether the source's terms allow re-uploading the data to Kaggle.

## If something fails
- `403` / `kernels.update denied`: the username in the secret does not match the owner of the notebook, or the phone is not verified.
- `dataset not found` right after upload: Kaggle was still processing; the script retries three times. Re-run the workflow.
