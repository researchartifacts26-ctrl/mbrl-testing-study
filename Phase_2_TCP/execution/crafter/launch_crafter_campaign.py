"""Run the Crafter worker and package its output files."""
from pathlib import Path
import datetime, hashlib, json, os, subprocess, traceback, zipfile
from run_probability_diagnostic import logged_command

def sha(path):
    import hashlib
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''): h.update(b)
    return h.hexdigest()

def package_compact(root):
    root=Path(root); z=root.with_suffix('.zip');temp=z.with_name(z.name+'.writing')

    selected=[]
    for p in sorted(root.rglob('*')):
        if not p.is_file() or p.is_symlink() or p.name.endswith('.writing'): continue
        if 'target_journal' in p.parts or 'probe_journal' in p.parts: continue
        if p.name=='compact_manifest.json': continue
        if p.suffix.lower() in ('.pkl','.pt','.ckpt','.npy','.npz'): continue
        selected.append(p)
    manifest={'included_files':[{'path':str(p.relative_to(root)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in selected],
              'excluded':'Model weights and per-setting native journals; journals remain on Drive. Selected outcomes, raw probabilities, tables and logs are included.'}
    m=root/'compact_manifest.json';m.write_text(json.dumps(manifest,indent=2));selected.append(m)
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as archive:
        for p in selected: archive.write(p,arcname=root.name+'/'+str(p.relative_to(root)))
    os.replace(temp,z)
    return z

def launch(python,env,worker,options,config,checkpoint):
    root=Path(options['results_dir']);root.mkdir(parents=True,exist_ok=True)
    opt=root/'run_options.json'
    if opt.exists() and json.loads(opt.read_text())!=options:
        raise RuntimeError('Existing options differ. Use a new run_name, never overwrite another evaluation.')
    opt.write_text(json.dumps(options,indent=2))
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    log=root/f'campaign_{stamp}.log'
    command=[python,worker,'--options',opt,'--config',config,'--checkpoint',checkpoint]
    status={'status':'not_completed','log_file':str(log)}
    try:
        logged_command(command,log,cwd=Path(worker).parent,env=env)
        status=json.loads((root/'status.json').read_text())
        if status.get('status')!='completed': raise RuntimeError('Worker exited without a complete result manifest.')
    except BaseException as exc:
        status={'status':'not_completed','error_type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc(),
                'resume':'Rerun the same notebook with identical options and the same GPU type. Completed chunks remain on Drive.'}
        (root/f'launcher_{stamp}.json').write_text(json.dumps(status,indent=2))
        print('\nStopped without marking the evaluation complete:',str(exc),flush=True)
    finally:
        archive=package_compact(root)
        print('\nSTATUS:',status.get('status'),flush=True)
        print('ZIP TO UPLOAD:',archive,flush=True)
        print('Drive journals are preserved for resume. Do not merge results from another run name.',flush=True)
    return archive,status
