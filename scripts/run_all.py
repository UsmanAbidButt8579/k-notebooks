#!/usr/bin/env python3
"""Daily entry point: publish a hand-made notebook from queue/ if there is one,
otherwise let the PC build and publish a fresh automatic notebook."""
import subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
queue = HERE.parent / 'queue'
queued = [p for p in queue.iterdir() if p.is_dir()] if queue.exists() else []
script = 'publish_next.py' if queued else 'auto_daily.py'
print('Queue has', len(queued), 'item(s) ->', script)
sys.exit(subprocess.call([sys.executable, str(HERE / script)]))
