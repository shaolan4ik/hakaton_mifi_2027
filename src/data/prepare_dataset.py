"""Prepare data/processed from data/marketscreener-2026-10-v1; paths are project-relative."""
import argparse
from copy import deepcopy
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path

from src.data import split_dataset,verify_split
from src.data.expand_variant_e import expand,METADATA,MANIFEST_NAME
from src.labels import generate_variant_e

ROOT=Path(__file__).resolve().parents[2]


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def save(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def project_path(value):
    return (ROOT / Path(value).expanduser()).resolve()


def relative_path(value):
    return Path(os.path.relpath(value, ROOT)).as_posix()


def prepare(source="data/marketscreener-2026-10-v1",output="data/processed",reference=None):
    source=project_path(source);output=project_path(output)
    if (source/'raw/marketscreener').is_dir():source=source/'raw/marketscreener'
    if not source.is_dir():raise FileNotFoundError(f'Input directory not found: {source}')
    if output.exists():raise FileExistsError(f'Output already exists: {output}')
    if output.is_relative_to(ROOT) and not any(output.is_relative_to(ROOT/p) for p in ['data/processed','artifacts']):
        raise ValueError('Generated output inside the repository must be under data/processed or artifacts')
    protected=[source]
    if reference is not None:
        reference=project_path(reference)
        if not reference.is_dir():raise FileNotFoundError(reference)
        protected.append(reference)
    if any(output==p or output.is_relative_to(p) or p.is_relative_to(output) for p in protected):
        raise ValueError('Output must be separate from the input/reference directories')
    split_config=json.loads((ROOT/'configs/split_config.json').read_text(encoding='utf-8'))
    label_config=json.loads((ROOT/'configs/variant_e.json').read_text(encoding='utf-8'))
    if split_config['splits']!=label_config['splits']:raise ValueError('Label and candle split boundaries differ')
    inputs=sorted(source.rglob('*.csv'))
    if not inputs:raise ValueError('No daily CSVs found')
    # Validate layout and source bytes before creating output. No source edits.
    input_hashes={p.relative_to(source).as_posix():digest(p) for p in inputs}
    for p in inputs:
        if len(p.relative_to(source).parts)!=2:raise ValueError(f'Expected YYYY-MM-DD/SYMBOL.csv: {p}')
    code_files=[Path(__file__),ROOT/'src/data/split_dataset.py',ROOT/'src/data/verify_split.py',ROOT/'src/data/expand_variant_e.py',ROOT/'src/labels/generate_variant_e.py',ROOT/'configs/variant_e.json',ROOT/'configs/split_config.json']
    hashes={p.relative_to(ROOT).as_posix():digest(p) for p in code_files}
    output.mkdir(parents=True)
    report={'status':'running','startedAt':datetime.now(timezone.utc).isoformat(),'source':relative_path(source),'output':relative_path(output),'inputHashes':input_hashes,'codeHashes':hashes,'trainingPerformed':False,'apiUsed':False}
    save(output/'preparation.json',report)
    # Original procedures keep their defaults; runtime overrides are restored even on failure.
    saved_split=(split_dataset.SOURCE_DIR,split_dataset.OUTPUT_DIR,split_dataset.config)
    saved_verify=(verify_split.SOURCE_DIR,verify_split.OUTPUT_DIR,verify_split.REPORT_PATH)
    try:
        splits=output/'splits';labels=output/'labels';ready=output/'ready'
        split_dataset.SOURCE_DIR=source;split_dataset.OUTPUT_DIR=splits;split_dataset.config=deepcopy(split_config)
        split_dataset.main()
        verify_split.SOURCE_DIR=source;verify_split.OUTPUT_DIR=splits;verify_split.REPORT_PATH=output/'split-verification.json'
        verify_split.main()
        arguments=['--input',str(splits),'--output',str(labels),'--config',str(ROOT/'configs/variant_e.json')]
        if reference is not None:arguments+=['--compare-reference',str(reference)]
        if generate_variant_e.main(arguments)!=0:raise ValueError('Generated labels do not match reference')
        generated=json.loads((labels/'generation-report.json').read_text(encoding='utf-8'))
        # Bridge the already verified generator output to the existing expansion interface.
        statistics={s:{'files':0,'rows':0} for s in split_config['splits']}
        for f in generated['files']:
            s=Path(f['path']).parts[0];statistics[s]['files']+=1;statistics[s]['rows']+=f['rows']
        label_manifest={'variant':'E','split_version':split_config['split_version'],'splits':split_config['splits'],'split_key':'timestamp','purge_embargo_applied':False,'is_labeled_filter_applied':False,'sample_eligibility_verified':False,'input_files':generated['symbols'],'input_rows':generated['outputRows'],'statistics':statistics,'metadata_sha256':{name:digest(labels/name) for name in METADATA},'files':generated['files']}
        save(labels/MANIFEST_NAME,label_manifest)
        expand(ROOT,ready,labels,splits)
        # Generated training configuration points only to external files/results.
        configs=output/'configs';configs.mkdir()
        local_split=deepcopy(split_config)
        local_split.update(source_dir=relative_path(source),output_dir=relative_path(splits))
        save(configs/'split_config.json',local_split)
        cnn=json.loads((ROOT/'configs/cnn65_config_relative.json').read_text(encoding='utf-8'))
        cnn.pop('labels_dir',None);cnn.update(data_dir=relative_path(ready),artifacts_dir='artifacts',split_config=relative_path(configs/'split_config.json'))
        cnn['training']['device']='cpu'
        save(configs/'cnn65.json',cnn)
        if {p.relative_to(source).as_posix():digest(p) for p in source.rglob('*.csv')}!=input_hashes:raise RuntimeError('Input changed during preparation')
        if any(digest(ROOT/p)!=v for p,v in hashes.items()):raise RuntimeError('Code/configuration changed during preparation')
        report.update(status='complete',finishedAt=datetime.now(timezone.utc).isoformat(),rows=generated['outputRows'],symbols=generated['symbols'],files=len(generated['files']),readyDirectory=relative_path(ready),cnnConfig=relative_path(configs/'cnn65.json'),referenceMatches=generated.get('matchesReference'),sourceUnchanged=True)
        save(output/'preparation.json',report)
        return report
    except Exception as exc:
        report.update(status='failed',error=type(exc).__name__+': '+str(exc));save(output/'preparation.json',report)
        raise
    finally:
        split_dataset.SOURCE_DIR,split_dataset.OUTPUT_DIR,split_dataset.config=saved_split
        verify_split.SOURCE_DIR,verify_split.OUTPUT_DIR,verify_split.REPORT_PATH=saved_verify


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default='data/marketscreener-2026-10-v1')
    parser.add_argument('--output',type=Path,default='data/processed')
    parser.add_argument('--compare-reference',type=Path)
    args=parser.parse_args()
    result=prepare(args.input,args.output,args.compare_reference)
    print(json.dumps({k:result[k] for k in ['status','rows','symbols','readyDirectory','cnnConfig']},ensure_ascii=False))


if __name__=='__main__':main()
