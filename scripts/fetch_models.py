"""Retrieve the two pinned Menagerie models without replacing existing data."""
from pathlib import Path
import subprocess
import tempfile
import shutil

REVISION = '370c43965323c0944b433b202aac5058b5f907a9'
ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / 'vendor/mujoco_menagerie'

def git(*args, cwd):
    return subprocess.check_output(['git', *args], cwd=cwd, text=True).strip()

def main():
    if TARGET.exists():
        revision = git('rev-parse', 'HEAD', cwd=TARGET)
        if revision != REVISION:
            raise SystemExit('Existing model revision differs. Preserve it and select a separate model directory.')
        for name in ('universal_robots_ur5e/scene.xml', 'robotiq_2f85/2f85.xml'):
            if not (TARGET / name).is_file():
                raise SystemExit('The existing checkout is incomplete. Preserve it before repair.')
        print('Pinned models are present.')
        return
    TARGET.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TARGET.parent) as tmp:
        checkout = Path(tmp) / 'models'
        checkout.mkdir()
        git('init', cwd=checkout)
        git('remote', 'add', 'origin', 'https://github.com/google-deepmind/mujoco_menagerie.git', cwd=checkout)
        git('sparse-checkout', 'init', '--cone', cwd=checkout)
        git('sparse-checkout', 'set', 'universal_robots_ur5e', 'robotiq_2f85', cwd=checkout)
        git('fetch', '--depth', '1', 'origin', REVISION, cwd=checkout)
        git('checkout', '--detach', 'FETCH_HEAD', cwd=checkout)
        if git('rev-parse', 'HEAD', cwd=checkout) != REVISION:
            raise SystemExit('Model revision check failed.')
        shutil.move(str(checkout), TARGET)
    print('Pinned models are ready.')

if __name__ == '__main__':
    main()
