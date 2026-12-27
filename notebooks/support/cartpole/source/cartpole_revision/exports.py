"""Immutable export/merge for disjoint worker accounts. No Drive locking."""
from __future__ import annotations
import json,zipfile
from pathlib import Path
from .util import digest,sha256,read_json,write_json,utcnow,atomic_bytes

def export_worker(root,output_path):
    root=Path(root);output_path=Path(output_path);identity=read_json(root/'campaign_identity.json')
    files=[]
    for relative in ['campaign_identity.json','workload_plan.json','jobs','native','assets','validation','status']:
        target=root/relative
        for p in ([target] if target.is_file() else sorted(target.rglob('*')) if target.exists() else []):
            if p.is_file() and not p.name.startswith('.pending_'):
                files.append({'path':str(p.relative_to(root)),'sha256':sha256(p),'bytes':p.stat().st_size})
    manifest={'schema_version':1,'kind':'disjoint_worker_export','created_at':utcnow(),'campaign_identity':identity,'files':files}
    output_path.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output_path,'w',zipfile.ZIP_DEFLATED) as z:
        for entry in files:z.write(root/entry['path'],entry['path'])
        z.writestr('EXPORT_MANIFEST.json',json.dumps(manifest,sort_keys=True))
    return {'export_path':str(output_path),'sha256':sha256(output_path),'file_count':len(files),'note':'Full committed raw/state export; stop the owning worker or export a quiescent run boundary.'}

def merge_worker_exports(archives,destination):
    """Validate the whole merge before creating the new consolidated directory.

    Input exports must be made at a stopped boundary. Different worker histories
    of one job are rejected, even when the filesystem paths look the same.
    """
    destination=Path(destination)
    if destination.exists() and any(destination.iterdir()):raise ValueError('Merge destination must be empty; no existing evidence is overwritten')
    entries={};identity=None;plans=[];receipt=[]
    for source in map(Path,archives):
        with zipfile.ZipFile(source) as z:
            manifest=json.loads(z.read('EXPORT_MANIFEST.json'))
            if manifest.get('kind')!='disjoint_worker_export':raise ValueError('Not a worker export')
            if identity is None:identity=manifest['campaign_identity']
            elif manifest['campaign_identity']!=identity:raise ValueError('Worker scientific/source identity or worker_count differs')
            for item in manifest['files']:
                rel=Path(item['path'])
                if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe export path')
                data=z.read(item['path'])
                from hashlib import sha256 as hash_bytes
                if len(data)!=item['bytes'] or hash_bytes(data).hexdigest()!=item['sha256']:raise ValueError('Worker export integrity failure')
                if item['path']=='workload_plan.json':plans.append(json.loads(data));continue
                if item['path'] in entries and entries[item['path']]['sha256']!=item['sha256']:
                    raise ValueError('Conflicting worker histories/artifacts at '+item['path']+'; no files merged')
                entries[item['path']]={**item,'source':str(source)}
            receipt.append({'archive':str(source),'sha256':sha256(source),'files':len(manifest['files'])})
    if not identity:raise ValueError('No worker archives supplied')
    # Reopen only validated archives when writing; no untrusted filenames in shell.
    destination.mkdir(parents=True,exist_ok=True)
    opened={}
    try:
        for rel,item in entries.items():
            if item['source'] not in opened:opened[item['source']]=zipfile.ZipFile(item['source'])
            z=opened[item['source']]
            atomic_bytes(destination/rel,z.read(rel))
    finally:
        for z in opened.values():z.close()
    if plans:write_json(destination/'workload_plan.json',plans[0])
    write_json(destination/'MERGE_RECEIPT.json',{'campaign_identity':identity,'inputs':receipt,'unique_files':len(entries),'duplicate_identical_files_reused':True,'cross_account_locks_used':False})
    return {'root':str(destination),'unique_files':len(entries),'conflicts':0,'inputs':len(receipt)}

