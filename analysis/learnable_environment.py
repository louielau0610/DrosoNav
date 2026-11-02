"""Install the already downloaded experiment dependencies on WSL's native disk."""
from pathlib import Path
import shutil
import subprocess

cache = Path('/opt/malecns-learning-wheels')
cache.mkdir(exist_ok=True)
wheels = list(Path('/tmp').glob('pip-unpack-*/*.whl'))
for path in wheels:
    shutil.copyfile(path, cache / path.name)
print('copied local wheel files', len(wheels), flush=True)
venv = Path('/opt/malecns-learning-venv')
if not (venv / 'bin/python').exists():
    subprocess.run(['python3', '-m', 'venv', '--system-site-packages', str(venv)], check=True)
subprocess.run([str(venv / 'bin/python'), '-m', 'pip', 'install', '--no-index',
                '--find-links', str(cache), 'torch==2.6.0'], check=True)
subprocess.run([str(venv / 'bin/python'), str(Path(__file__).with_name('learnable_inspect.py'))], check=True)
