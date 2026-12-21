"""Original r10 + er_10 baseline: Classic_ML_descision_2.ipynb, cells 33/54."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EPS = 1e-12


def features(close):
    close = np.asarray(close,dtype=np.float64)
    log_close = np.log(close+EPS)
    r10,er10 = np.full(len(close),np.nan),np.full(len(close),np.nan)
    if len(close)>10:
        r10[10:] = log_close[10:]-log_close[:-10]
        abs_diff = np.abs(np.diff(close,prepend=np.nan))
        er10[10:] = np.abs(close[10:]-close[:-10]) / (
            pd.Series(abs_diff).rolling(10,min_periods=10).sum().to_numpy()[10:]+EPS)
    return np.column_stack([r10,er10]).astype(np.float32)


def fit_thresholds(train_features):
    x=np.asarray(train_features,dtype=np.float32)
    if x.ndim!=2 or x.shape[1]!=2 or len(x)==0 or not np.isfinite(x).all():
        raise ValueError('Expected finite train r10/er_10 matrix')
    return {'t_r10':float(np.quantile(np.abs(x[:,0]),.67)),
            't_er10':float(np.quantile(x[:,1],.50))}


def predict(x, thresholds):
    x=np.asarray(x,dtype=np.float32)
    if x.ndim!=2 or x.shape[1]!=2 or not np.isfinite(x).all():
        raise ValueError('Expected finite r10/er_10 matrix')
    r10_val,er10_val=x[:,0],x[:,1]
    t_r10,t_er10=thresholds['t_r10'],thresholds['t_er10']
    y_pred_rule=np.full(len(x),1,dtype=np.int8)
    y_pred_rule[(r10_val >= t_r10) & (er10_val >= t_er10)]=2
    y_pred_rule[(r10_val <= -t_r10) & (er10_val >= t_er10)]=0
    return y_pred_rule-1


def main():
    from src.data.datasetCNN import DatasetCNN
    from src.models.predictCNN import CNNPredictor
    parser=argparse.ArgumentParser(description='Freeze original notebook baseline thresholds from train only')
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data/processed/ready')
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/rule-thresholds.json')
    args=parser.parse_args()
    args.data_dir=(ROOT/args.data_dir).resolve();args.output=(ROOT/args.output).resolve()
    if args.output.exists():parser.error('Output already exists')
    cnn=CNNPredictor(ROOT/'deployment/cnn65/no_rd')
    cfg=dict(cnn.config);cfg.pop('labels_dir',None);cfg['data_dir']=str(args.data_dir.resolve())
    ds=DatasetCNN(cfg,'train',cnn.normalizer,root=ROOT)
    parts=[]
    for i,b in enumerate(ds.blocks,1):
        parts.append(features(b.features[:,3])[b.ends])
        if i%40==0:print(f'train {i}/{len(ds.blocks)}',flush=True)
    x=np.concatenate(parts)
    thresholds=fit_thresholds(x)
    if len(x)!=4461084 or f"{thresholds['t_r10']:.6f}"!='0.003385' or f"{thresholds['t_er10']:.4f}"!='0.3043':
        raise ValueError('Train count or thresholds differ from saved notebook output; investigate before test')
    inputs=[]
    for b in ds.blocks:
        p=args.data_dir/'train'/f'symbol={b.symbol}.csv.gz'
        with p.open('rb') as stream:h=hashlib.file_digest(stream,'sha256').hexdigest()
        inputs.append({'path':'train/'+p.name,'sha256':h})
    report={'method':'original_notebook_r10_er10','source_notebook':'notebooks/Classic_ML_descision_2.ipynb',
        'source_cell':54,'calibration_split':'train','train_windows':len(x),'train_symbols':len(ds.blocks),
        'quantile_abs_r10':.67,'quantile_er10':.50,'input_feature_dtype':'float32',
        'thresholds':thresholds,'matches_saved_rounded_notebook_thresholds':True,'inputs':inputs,
        'note':'Train window count and rounded thresholds match saved notebook; original arrays not archived for key-by-key comparison.'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='inputs'},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
