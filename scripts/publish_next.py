#!/usr/bin/env python3
"""Publish the next queued notebook (and its dataset) to Kaggle, then archive it.

Queue layout (one folder per notebook):
    queue/<NN_short_name>/
        notebook.ipynb        the executed notebook
        meta.json             see docs/SETUP.md
        data/                 the data files used by the notebook

Environment:
    KAGGLE_USERNAME, KAGGLE_KEY   Kaggle API credentials (GitHub Secrets)
    KAGGLE_VISIBILITY             'private' (default) or 'public'
Usage:
    python scripts/publish_next.py            # publish the oldest queued folder
    python scripts/publish_next.py --dry-run  # show what would happen, run nothing
"""
import argparse, json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUEUE, PUBLISHED, NOTEBOOKS, DATA = ROOT / 'queue', ROOT / 'published', ROOT / 'notebooks', ROOT / 'data'
REQUIRED = ['title', 'notebook_slug', 'dataset_slug', 'dataset_title', 'license']

def run(cmd, dry):
    print('$', ' '.join(cmd))
    if dry: return
    subprocess.run(cmd, check=True)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dry-run', action='store_true'); a = ap.parse_args()
    user = os.environ.get('KAGGLE_USERNAME', 'YOUR_KAGGLE_USERNAME')
    if not a.dry_run and 'KAGGLE_KEY' not in os.environ: sys.exit('KAGGLE_USERNAME / KAGGLE_KEY are not set.')
    folders = sorted(p for p in QUEUE.iterdir() if p.is_dir()) if QUEUE.exists() else []
    if not folders: print('Queue is empty, nothing to publish.'); return
    src = folders[0]; meta = json.loads((src / 'meta.json').read_text())
    missing = [k for k in REQUIRED if not meta.get(k)]
    if missing: sys.exit(f'{src.name}: meta.json is missing {missing}. Not publishing (the licence must be chosen by you).')
    private = os.environ.get('KAGGLE_VISIBILITY', 'private').lower() != 'public'
    print(f'Publishing {src.name}: "{meta["title"]}" as {"PRIVATE" if private else "PUBLIC"}')

    with tempfile.TemporaryDirectory() as td:
        td = Path(td); dsdir, kdir = td / 'dataset', td / 'kernel'; dsdir.mkdir(); kdir.mkdir()
        has_data = (src / 'data').exists() and any((src / 'data').iterdir())
        if has_data:
            for f in (src / 'data').iterdir(): shutil.copy(f, dsdir / f.name)
            (dsdir / 'dataset-metadata.json').write_text(json.dumps({
                'title': meta['dataset_title'], 'id': f'{user}/{meta["dataset_slug"]}',
                'licenses': [{'name': meta['license']}], 'subtitle': meta.get('dataset_subtitle', '')}, indent=2))
            run(['kaggle', 'datasets', 'create', '-p', str(dsdir), '--dir-mode', 'skip'], a.dry_run)
            if not a.dry_run: time.sleep(90)            # give Kaggle time to process the dataset
        shutil.copy(src / 'notebook.ipynb', kdir / 'notebook.ipynb')
        (kdir / 'kernel-metadata.json').write_text(json.dumps({
            'id': f'{user}/{meta["notebook_slug"]}', 'title': meta['title'], 'code_file': 'notebook.ipynb',
            'language': 'python', 'kernel_type': 'notebook', 'is_private': 'true' if private else 'false',
            'enable_gpu': 'false', 'enable_internet': 'false',
            'dataset_sources': [f'{user}/{meta["dataset_slug"]}'] if has_data else [],
            'competition_sources': [], 'kernel_sources': []}, indent=2))
        for attempt in range(1, 4):
            try: run(['kaggle', 'kernels', 'push', '-p', str(kdir)], a.dry_run); break
            except subprocess.CalledProcessError:
                if attempt == 3: raise
                print('Push failed (dataset may still be processing), retrying in 120 s'); time.sleep(120)

    if a.dry_run: print('Dry run finished; nothing was moved.'); return
    # archive: copy notebook and data into the public repo layout, move the queue folder to published/
    NOTEBOOKS.mkdir(exist_ok=True); shutil.copy(src / 'notebook.ipynb', NOTEBOOKS / f'{src.name}.ipynb')
    if has_data: shutil.copytree(src / 'data', DATA / meta['dataset_slug'], dirs_exist_ok=True)
    PUBLISHED.mkdir(exist_ok=True); shutil.move(str(src), str(PUBLISHED / src.name))
    print('Done.')

if __name__ == '__main__': main()
