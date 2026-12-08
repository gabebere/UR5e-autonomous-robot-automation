"""Paired seeded synthetic-sensing trials, with all failures retained."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
import mujoco
import numpy as np
from .pick_place import run_trial, SETTINGS
from .sensing import noisy_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--output', type=Path, default=Path('results/sensing_seeds'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    reports = []
    for seed in args.seeds:
        for retry in (False, True):
            rows, report = run_trial(displaced=True, retry=retry, sensor_config=noisy_config(seed))
            path = args.output / f'seed_{seed}_retry_{int(retry)}.csv'
            with path.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(rows)
            reports.append(report)
            metadata = dict(trials=reports, seeds=args.seeds, settings=SETTINGS,
                            versions=dict(python=platform.python_version(), numpy=np.__version__, mujoco=mujoco.__version__),
                            source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},
                            model_revision='370c43965323c0944b433b202aac5058b5f907a9',
                            caveat='Only sensing varies; object pose, geometry, mass and friction are fixed. Small sample, not general robustness.')
            (args.output / 'summary.json').write_text(json.dumps(metadata, indent=2)+'\n')
            print(seed, retry, report['state'], report['success'], report['placement_error_m'], flush=True)


if __name__ == '__main__':
    main()
