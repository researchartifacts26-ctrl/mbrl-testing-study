"""Create the pinned DreamerV3 runtime."""
from __future__ import annotations

import datetime as dt

import json

import os

import shutil

import subprocess

import sys

import traceback

from pathlib import Path

from dreamer_probe_support import SOURCE_COMMIT, dump_json, prepare_assets, package_reports

REQUIREMENTS = [
    'numpy==1.26.4', 'jax[cuda12]==0.4.33', 'jaxlib==0.4.33',
    'chex==0.1.87', 'optax==0.2.5', 'ninjax==3.6.2',
    'elements==3.21.0', 'portal==3.7.4', 'granular==0.21.2', 'scope==0.6.3',
    'einops==0.8.2', 'jaxtyping==0.3.7', 'ruamel.yaml==0.19.1',
    'gym==0.26.2', 'crafter==1.1.0', 'opensimplex==0.4.5.1',
    'numba==0.61.2', 'scipy==1.14.1', 'pillow==11.3.0', 'imageio==2.37.0',
    'colored_traceback==0.4.2', 'tqdm==4.67.3',
    'nvidia-cuda-nvcc-cu12==12.1.105',
    'pandas==2.2.3', 'scikit-learn==1.6.1', 'matplotlib==3.9.4',
]

def logged_command(command, log_path, *, cwd=None, env=None):
    command = list(map(str, command))
    with Path(log_path).open('a', encoding='utf-8') as log:
        log.write('\nCOMMAND: ' + ' '.join(command) + '\n'); log.flush()
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in process.stdout:
                log.write(line); log.flush()
                print(line, end='', flush=True)
            code = process.wait()
        except BaseException:
            process.terminate()
            try: process.wait(timeout=10)
            except subprocess.TimeoutExpired: process.kill(); process.wait()
            raise
        if code:
            raise RuntimeError(f'Command exited with status {code}; see {Path(log_path).name}.')

def prepare_runtime(work, report_dir):
    work, report_dir = Path(work), Path(report_dir)
    repo = work/'upstream_source'
    if repo.exists():
        if not (repo/'.git').is_dir(): raise RuntimeError(f'Unexpected existing source directory: {repo}; not overwritten.')
        try:
            commit = subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
        except subprocess.CalledProcessError:

            logged_command(['git','-C',str(repo),'fetch','--depth','1','origin',SOURCE_COMMIT],report_dir/'source_install.log')
            logged_command(['git','-C',str(repo),'checkout','--detach','FETCH_HEAD'],report_dir/'source_install.log')
            commit = subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
        if commit != SOURCE_COMMIT:
            raise RuntimeError('Existing diagnostic checkout has another commit. No source selection by performance.')
        if subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip():
            raise RuntimeError('Diagnostic source checkout is modified; no automatic reset or overwrite.')
    else:
        repo.mkdir(parents=True)
        for cmd in [ ['git','init',str(repo)],
                     ['git','-C',str(repo),'remote','add','origin','https://github.com/danijar/dreamerv3.git'],
                     ['git','-C',str(repo),'fetch','--depth','1','origin',SOURCE_COMMIT],
                     ['git','-C',str(repo),'checkout','--detach','FETCH_HEAD'] ]:
            logged_command(cmd, report_dir/'source_install.log')
    obtained = subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    if obtained != SOURCE_COMMIT: raise RuntimeError('Downloaded source commit did not match the explicit pin.')
    dump_json(report_dir/'source_version.json', {
        'upstream_commit':obtained, 'selection':'Pinned DreamerV3 source snapshot.',
        'historical_commit_proven':False, 'repository':'https://github.com/danijar/dreamerv3',
        'constructor_and_environment_setup_basis':'Crafter environment wrapper and stored model configuration.'})

    interpreter = sys.executable
    if not ((3,10) <= sys.version_info[:2] <= (3,12)):

        tools = work/'python_tools'; tools.mkdir(exist_ok=True)
        logged_command([sys.executable,'-m','pip','install','--disable-pip-version-check','--target',str(tools),'uv'],
                       report_dir/'runtime_install.log')
        toolenv = dict(os.environ); toolenv['PYTHONPATH']=str(tools)
        toolenv['UV_PYTHON_INSTALL_DIR']=str(work/'managed_python')
        toolenv['UV_CACHE_DIR']=str(work/'uv_cache')
        logged_command([sys.executable,'-m','uv','python','install','3.12'],report_dir/'runtime_install.log',env=toolenv)
        interpreter = subprocess.check_output([sys.executable,'-m','uv','python','find','3.12'],env=toolenv,text=True).strip()
    venv = work/'venv'
    py = venv/'bin/python'
    if not py.is_file():
        logged_command([interpreter,'-m','venv',str(venv)], report_dir/'runtime_install.log')
    req = '\n'.join(REQUIREMENTS)+'\n'
    (report_dir/'requirements_diagnostic.txt').write_text(req)
    logged_command([py,'-m','pip','install','--disable-pip-version-check','pip==25.0.1','setuptools==75.8.0','wheel==0.45.1'],
                   report_dir/'runtime_install.log')
    logged_command([py,'-m','pip','install','--disable-pip-version-check',*REQUIREMENTS],
                   report_dir/'runtime_install.log')

    env = dict(os.environ)
    env['PYTHONPATH'] = str(repo)+os.pathsep+str(Path(__file__).resolve().parent)
    env['XLA_PYTHON_CLIENT_PREALLOCATE']='false'
    env['SDL_VIDEODRIVER']='dummy'; env['MPLBACKEND']='Agg'
    freeze=subprocess.check_output([py,'-m','pip','freeze'],text=True,env=env)
    (report_dir/'pip_freeze.txt').write_text(freeze)
    logged_command([py,'-m','pip','check'],report_dir/'runtime_install.log',env=env)
    return py, repo, env
