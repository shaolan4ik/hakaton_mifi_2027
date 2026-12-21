"""Export a complete bundle from trained weights and notebook feature definitions."""
import argparse
import ast
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil

import lightgbm as lgb

ROOT=Path(__file__).resolve().parents[2]


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def export_bundle(model,features,notebook,output,metrics=None):
    model=Path(model).resolve();notebook=Path(notebook).resolve();output=Path(output).resolve()
    if output.exists():raise FileExistsError(f'Export directory already exists: {output}')
    columns=list(features)
    if len(columns)!=12 or len(set(columns))!=12:raise ValueError('Expected 12 unique feature names')
    booster=lgb.Booster(model_file=str(model))
    if booster.num_feature()!=12 or booster.num_model_per_iteration()!=3:raise ValueError('Wrong model dimensions')
    if booster.dump_model()['objective'].split()[0]!='multiclass':raise ValueError('Expected a multiclass model')
    n=json.loads(notebook.read_text(encoding='utf-8'));functions={};all_columns=None
    for cell in n['cells']:
        if cell['cell_type']!='code':continue
        for node in ast.parse(''.join(cell['source'])).body:
            if isinstance(node,ast.FunctionDef) and node.name in {'_window_features','compute_features_symbol','compute_features_final'}:
                functions[node.name]=ast.unparse(node)
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FEATURE_COLS_43' for t in node.targets):
                all_columns=ast.literal_eval(node.value)
    if len(functions)!=3 or all_columns is None:raise ValueError('Incomplete notebook feature definitions')
    if not set(columns).issubset(all_columns):raise ValueError('Unknown engineered feature')
    module='\n\n'.join(['import numpy as np\nimport pandas as pd\nfrom numpy.lib.stride_tricks import sliding_window_view','WINDOW_SIZE = 64\nEPS = 1e-12\nSQRT10 = np.sqrt(10.0)','FEATURE_COLS_43 = '+repr(all_columns),'FEATURE_COLS_FINAL = '+repr(columns),functions['_window_features'],functions['compute_features_symbol'],functions['compute_features_final']])+'\n'
    compile(module,'features_final.py','exec')
    evaluation=json.loads(Path(metrics).read_text(encoding='utf-8')) if metrics else None
    version='lgb12-'+sha(model)[:12]
    config={'model_name':'LightGBM','model_version':version,'window_size':64,'forecast_horizon':1,'label_horizon':10,'class_values':[-1,0,1],'use_rd':False,'label_alignment':'target_row'}
    output.mkdir(parents=True)
    def save(name,value):(output/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    shutil.copyfile(model,output/'lgb_12_final.txt');save('FEATURE_COLS_FINAL.json',columns);save('config.json',config)
    (output/'features_final.py').write_text(module,encoding='utf-8')
    save('feature-schema.json',{'timeframe':'1m','window_size':64,'raw_columns':['timestamp','open','high','low','close','volume'],'engineered_features':columns,'dtype':'float32','definition':'features_final.py','label_alignment':'target_row','rd_used':False})
    if evaluation is not None:save('evaluation.json',evaluation)
    (output/'model-card.md').write_text('# LightGBM direction-state 1m\n\nVersion: '+version+'\n\nInput: 64 closed one-minute OHLCV bars. Classes: -1, 0, 1.\nTarget: next row; label horizon: 10 bars. RD is excluded.\n\nMetrics are included only when an existing run report is supplied.\nTraining environment/date and independent-holdout status are not inferred from export time.\nExisting project limitations, including feature parity, remain applicable.\n',encoding='utf-8')
    order=['config.json','lgb_12_final.txt','FEATURE_COLS_FINAL.json','features_final.py'];h=hashlib.sha256()
    for name in order:h.update(name.encode());h.update((output/name).read_bytes())
    files=[{'path':p.name,'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(output.iterdir()) if p.is_file()]
    save('bundle-manifest.json',{'model_version':version,'bundle_id':h.hexdigest(),'bundle_file_order':order,'source_notebook_sha256':sha(notebook),'source_model_sha256':sha(model),'export_environment':{p:importlib.metadata.version(p) for p in ['numpy','pandas','lightgbm']},'training_repeated':False,'files':files})
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,default=ROOT/'artifacts/gbm/lgb_12_final.txt');parser.add_argument('--features',type=Path,default=ROOT/'artifacts/gbm/FEATURE_COLS_FINAL.json')
    parser.add_argument('--notebook',type=Path,default=ROOT/'notebooks/Classic_ML_descision_2.ipynb')
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/gbm/inference');parser.add_argument('--metrics',type=Path)
    args=parser.parse_args()
    for name in ['model','features','notebook','output','metrics']:
        if getattr(args,name) is not None:setattr(args,name,(ROOT/getattr(args,name)).resolve())
    result=export_bundle(args.model,json.loads(args.features.read_text(encoding='utf-8')),args.notebook,args.output,args.metrics)
    print('Exported:',result)


if __name__=='__main__':main()
