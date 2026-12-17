#!/usr/bin/env python3
"""Pick a Kaggle dataset, build a full EDA + ML notebook with notebook_builder, test-run it
on this PC, and push it to Kaggle with the dataset attached as a data source.

No AI is used and no Claude tokens are spent: all work happens on this computer.

Environment: KAGGLE_USERNAME, KAGGLE_KEY, KAGGLE_VISIBILITY ('private' default | 'public')
Usage:
    python scripts/auto_daily.py                 # full run
    python scripts/auto_daily.py --dry-run       # do everything except the Kaggle push
    python scripts/auto_daily.py --csv f.csv --dry-run   # test on a local file, no Kaggle at all
"""
import argparse, csv, datetime as dt, io, json, os, random, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import notebook_builder as nbb

ROOT = HERE.parent
STATE, NOTEBOOKS = ROOT / 'state', ROOT / 'notebooks'
TOPICS = ['health', 'sports', 'finance', 'energy', 'education', 'climate', 'movies', 'housing', 'food',
          'transport', 'music', 'economy', 'crime', 'science', 'cars', 'games', 'jobs', 'travel', 'retail', 'agriculture']
MAX_BYTES = 150 * 1024 * 1024
KAGGLE = [shutil.which('kaggle')] if shutil.which('kaggle') else [sys.executable, '-c', 'from kaggle.cli import main; main()']


def sh(cmd, check=True, cwd=None, timeout=None):
    print('$', ' '.join(str(c) for c in cmd)[:200])
    return subprocess.run(cmd, check=check, cwd=cwd, timeout=timeout, capture_output=True, text=True)


def load_state():
    f = STATE / 'used.json'
    return json.loads(f.read_text()) if f.exists() else {'used': [], 'bad': []}


def save_state(s):
    STATE.mkdir(exist_ok=True); (STATE / 'used.json').write_text(json.dumps(s, indent=2))


def slugify(t, n=45):
    return re.sub(r'-+', '-', re.sub(r'[^a-z0-9]+', '-', t.lower())).strip('-')[:n].strip('-')


def list_candidates(state, day):
    """Ask Kaggle for popular CSV datasets on today's topic. Returns a shuffled list of dicts."""
    rnd = random.Random(day.toordinal())
    topic = TOPICS[day.toordinal() % len(TOPICS)]
    variants = [['--search', topic, '--sort-by', 'hottest', '--file-type', 'csv', '--max-size', str(MAX_BYTES)],
                ['--search', topic, '--sort-by', 'hottest', '--file-type', 'csv'],
                ['--sort-by', 'hottest', '--file-type', 'csv']]
    rows = []
    for v in variants:
        for page in (1, 2):
            r = sh(KAGGLE + ['datasets', 'list', '-v', '--page', str(page)] + v, check=False)
            if r.returncode == 0 and r.stdout.strip():
                rows += list(csv.DictReader(io.StringIO(r.stdout)))
        if rows: break
    print(f'Topic "{topic}": {len(rows)} datasets listed')
    out = []
    for r in rows:
        ref = r.get('ref', '').strip()
        if not ref or ref in state['used'] or ref in state['bad']: continue
        try:
            if float(r.get('usabilityRating', 1) or 1) < 0.7: continue
        except ValueError:
            pass
        out.append({'ref': ref, 'title': r.get('title', ref)})
    rnd.shuffle(out)
    return out


def download(ref, dest):
    r = sh(KAGGLE + ['datasets', 'download', '-d', ref, '-p', str(dest), '--unzip'], check=False, timeout=900)
    if r.returncode != 0:
        print(r.stdout[-300:], r.stderr[-300:]); return None
    files = [p for p in Path(dest).rglob('*.csv') if p.stat().st_size <= MAX_BYTES]
    files = [p for p in files if p.stat().st_size > 2000]
    return max(files, key=lambda p: p.stat().st_size) if files else None


def suitable(csv_path):
    try:
        df = nbb.read_csv_any(csv_path)
    except Exception as e:
        print('unreadable:', e); return False
    if len(df) < 500 or df.shape[1] < 4 or df.shape[1] > 200:
        print(f'rejected: shape {df.shape}'); return False
    t, why = nbb.pick_target(df)
    if t is None:
        print('rejected: no usable target'); return False
    return True


def execute(nb_path, workdir, out_path):
    r = sh([sys.executable, '-m', 'jupyter', 'nbconvert', '--to', 'notebook', '--execute', str(nb_path),
            '--output', str(out_path), '--ExecutePreprocessor.timeout=1500'], check=False, cwd=workdir, timeout=3000)
    if r.returncode != 0:
        print(r.stderr[-1500:]); return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true'); ap.add_argument('--csv'); ap.add_argument('--tries', type=int, default=6)
    a = ap.parse_args()
    today = dt.date.today(); state = load_state()
    user = os.environ.get('KAGGLE_USERNAME', 'YOUR_KAGGLE_USERNAME')
    private = os.environ.get('KAGGLE_VISIBILITY', 'private').lower() != 'public'
    if not a.dry_run and 'KAGGLE_KEY' not in os.environ: sys.exit('KAGGLE_USERNAME / KAGGLE_KEY are not set.')

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        if a.csv:
            cands = [{'ref': 'local/' + Path(a.csv).stem, 'title': Path(a.csv).stem.replace('_', ' ').replace('-', ' ').title(), 'local': Path(a.csv)}]
        else:
            cands = list_candidates(state, today)
        done = False
        for c in cands[:a.tries]:
            ref, title = c['ref'], c['title']
            print(f'\n=== Trying {ref} ({title})')
            ddir = td / slugify(ref, 30); ddir.mkdir(exist_ok=True)
            if 'local' in c:
                shutil.copy(c['local'], ddir / c['local'].name); csv_path = ddir / c['local'].name
            else:
                csv_path = download(ref, ddir)
            if not csv_path or not suitable(csv_path):
                state['bad'].append(ref); continue
            nb_title = f'{title}: EDA and ML Prediction'[:90]
            slug = 'auto-' + slugify(ref.split('/')[-1], 40)
            source = (f'**Data:** [{title}](https://www.kaggle.com/datasets/{ref}) on Kaggle. '
                      'Please see the dataset page for its owner and licence.') if '/' in ref and 'local' not in c else ''
            nb_path = td / f'{slug}.ipynb'
            nbb.build(csv_path, nb_title, title, source, nb_path)
            ex_path = td / f'{slug}_executed.ipynb'
            print('Test-running the notebook on this PC ...')
            if not execute(nb_path, csv_path.parent, ex_path):
                state['bad'].append(ref); continue
            NOTEBOOKS.mkdir(exist_ok=True)
            keep = NOTEBOOKS / f'{today.isoformat()}_{slug}.ipynb'
            shutil.copy(ex_path, keep); print('Saved', keep.name)
            if a.dry_run or 'local' in c:
                print('Dry run / local file: nothing pushed to Kaggle.'); done = True; break
            kdir = td / 'kernel'; kdir.mkdir()
            shutil.copy(nb_path, kdir / 'notebook.ipynb')
            (kdir / 'kernel-metadata.json').write_text(json.dumps({
                'id': f'{user}/{slug}', 'title': nb_title, 'code_file': 'notebook.ipynb', 'language': 'python',
                'kernel_type': 'notebook', 'is_private': 'true' if private else 'false', 'enable_gpu': 'false',
                'enable_internet': 'false', 'dataset_sources': [ref], 'competition_sources': [], 'kernel_sources': []}, indent=2))
            ok = False
            for attempt in range(1, 4):
                r = sh(KAGGLE + ['kernels', 'push', '-p', str(kdir)], check=False)
                print(r.stdout[-400:], r.stderr[-400:])
                if r.returncode == 0: ok = True; break
                time.sleep(60)
            if not ok:
                print('Kaggle push failed; keeping dataset for tomorrow.'); keep.unlink(missing_ok=True); break
            state['used'].append(ref); done = True
            STATE.mkdir(exist_ok=True)
            with open(STATE / 'log.csv', 'a', encoding='utf-8') as f:
                f.write(f'{today},{ref},{slug},{"private" if private else "public"}\n')
            break
        save_state(state)
        if not done: print('No notebook was published today.'); sys.exit(1)
    print('Done.')


if __name__ == '__main__':
    main()
