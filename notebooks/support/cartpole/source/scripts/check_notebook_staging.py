"""Local release check: mocked Colab mounting, real ZIP staging and review cells.

No Google account, user checkpoint, training or network access is used.
Run in a fresh process: python scripts/check_notebook_staging.py PACKAGE.zip
"""
from __future__ import annotations
import contextlib,importlib.abc,io,json,shutil,sys,tempfile,types,zipfile
from pathlib import Path

class NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname=='torch' or fullname.startswith('torch.'):
            raise AssertionError('Notebook setup/config/read-only review unexpectedly imported Torch')

def main(archive_path):
    archive_path=Path(archive_path).resolve()
    with zipfile.ZipFile(archive_path) as archive:
        notebooks={name:json.loads(archive.read(name)) for name in (
            'MuZero_CartPole_Complete_Experiments.ipynb','MuZero_CartPole_Review_and_Analysis.ipynb')}
    with tempfile.TemporaryDirectory(prefix='cartpole_notebook_check_') as folder:
        root=Path(folder);content=root/'content'
        destination=content/'drive/MyDrive/mbrl-testing-revision/packages'/archive_path.name
        destination.parent.mkdir(parents=True);shutil.copy2(archive_path,destination)
        colab=types.ModuleType('google.colab')
        def no_upload(*args,**kwargs):raise AssertionError('Saved package should be reused without upload/download')
        colab.drive=types.SimpleNamespace(mount=no_upload)
        colab.files=types.SimpleNamespace(upload=no_upload,download=no_upload)
        google=types.ModuleType('google');google.__path__=[];google.colab=colab
        sys.modules['google']=google;sys.modules['google.colab']=colab
        sys.meta_path.insert(0,NoTorch())
        context={};captured=io.StringIO()
        def run_cell(cell):
            source=cell['source'];source=''.join(source) if isinstance(source,list) else source
            source=source.replace('/content',str(content))
            exec(compile(source,'release_notebook_cell','exec'),context)
        experiment=notebooks['MuZero_CartPole_Complete_Experiments.ipynb']
        boot=next(c for c in experiment['cells'] if c['cell_type']=='code' and 'from google.colab import drive, files' in ''.join(c['source']))
        config=next(c for c in experiment['cells'] if c['cell_type']=='code' and 'MODE = ' in ''.join(c['source']))
        with contextlib.redirect_stdout(captured):
            run_cell(boot)
            marker=context['PACKAGE_ROOT']/'_verified_archive.json';first_marker=marker.stat().st_mtime_ns
            run_cell(boot)
            assert marker.stat().st_mtime_ns==first_marker
            run_cell(config)
            assert context['config'].mode=='preflight'
            assert context['config'].budget==500 and context['config'].horizon==500
            assert not context['config'].accept_declared_planning_profile
            review_notebook=notebooks['MuZero_CartPole_Review_and_Analysis.ipynb']
            for cell in review_notebook['cells']:
                if cell['cell_type']=='code':run_cell(cell)
            result=context['review_result']
            assert result['committed_jobs']==0 and result['integrity_issues']==0
            assert Path(result['diagnostic_zip']).is_file()
            assert 'torch' not in sys.modules
        print(json.dumps({'archive':archive_path.name,'archive_staging_verified':True,
                          'second_staging_reused':True,'default_preflight_configuration_verified':True,
                          'all_review_code_cells_executed':True,'review_torch_imports':False,
                          'review_scope':'empty partial study, not production evidence'},indent=2))

if __name__=='__main__':main(sys.argv[1])
