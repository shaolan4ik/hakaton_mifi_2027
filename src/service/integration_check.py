"""Runnable acceptance check: saved fixtures -> real worker/model -> mock receiver."""
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
from unittest.mock import patch

import torch

from src.models.predictCNN import CNNPredictor
from src.models.predictLightGBM import LightGBMPredictor
from src.service.mock_receiver import MockReceiver, validate_result
from src.service.worker import InferenceWorker, bundle_fingerprint
from src.transport.marketscreener import ContractError, MINUTE_MS, utc_ms

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = [ROOT/'fixtures/marketscreener/response_001.json', ROOT/'fixtures/marketscreener/response_002.json']


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def iso(timestamp):
    return datetime.fromtimestamp(timestamp/1000,timezone.utc).isoformat(timespec='milliseconds').replace('+00:00','Z')


def run_check():
    torch.set_num_threads(1)
    fixtures = [json.loads(p.read_text(encoding='utf-8')) for p in FIXTURES]
    manifest = json.loads((ROOT/'manifests/model-manifest.json').read_text(encoding='utf-8'))
    entries = {m['id']:m for m in manifest['models']}
    paths = [*FIXTURES, Path(__file__), ROOT/'src/service/mock_receiver.py',
             ROOT/'src/service/worker.py', ROOT/'src/transport/marketscreener.py',
             ROOT/'src/models/predictCNN.py',ROOT/'src/models/predictLightGBM.py']
    for model_id in ['lightgbm','cnn65']:
        entry = entries[model_id]
        paths.extend(ROOT/entry['bundle_directory']/f for f in entry['bundle_file_order'])
    hashes = {str(p.relative_to(ROOT)):digest(p) for p in paths}
    report = {'status':'running','checkedAt':datetime.now(timezone.utc).isoformat(),
              'scope':'direction-state 1m; frozen no-RD models; local fixtures and in-memory mock',
              'outputSchema':'direction-result-v1','environment':{'python':platform.python_version(),'os':platform.platform(),'device':'cpu','packages':{p:importlib.metadata.version(p) for p in ['numpy','pandas','torch','lightgbm']}},
              'inputHashes':hashes,'models':{},'apiCalled':False,'trainingPerformed':False,
              'normalizationFitted':False,'persistentServicesUsed':False}
    for model_id,cls in [('lightgbm',LightGBMPredictor),('cnn65',CNNPredictor)]:
        entry = entries[model_id]
        directory = ROOT/entry['bundle_directory']
        predictor = cls(directory)
        bundle = bundle_fingerprint(directory,'lightgbm' if model_id=='lightgbm' else 'cnn')
        require(bundle==entry['bundle_id'],'Manifest/bundle version mismatch')
        require(not predictor.config['use_rd'],'Only no-RD models belong to this slice')
        cases=[]
        def worker_for(receiver):
            predictor.stream.reset()
            return InferenceWorker(predictor,receiver,bundle_id=bundle,
                                   mode='replay',allow_inferred_timestamps=True)
        receiver=MockReceiver()
        worker=worker_for(receiver)
        first_results=[]
        for payload in fixtures:
            first_results.extend(worker.process(deepcopy(payload),now_ms=utc_ms(payload['generatedAt'])))
        received_before=len(receiver.received)
        require(received_before>0,'No actual model result reached mock')
        for payload in receiver.received:
            validate_result(payload)
            require(payload['bundleId']==bundle,'Wrong bundle at receiver')
        cases.append({'case':'ready_fixture_to_real_model_to_mock','passed':True,
                      'received':received_before,'statuses':dict(Counter(r['status'] for r in first_results))})
        repeated=[]
        for payload in fixtures:
            repeated.extend(worker.process(deepcopy(payload),now_ms=utc_ms(payload['generatedAt'])))
        require(len(receiver.received)==received_before,'Duplicate was delivered to mock')
        require(sum(r['status']=='DUPLICATE' for r in repeated)==received_before,'Repeated READY windows were not duplicate-safe')
        cases.append({'case':'repeat_does_not_duplicate_results','passed':True,
                      'receivedAfterRepeat':len(receiver.received)})
        restarted=worker_for(receiver)
        last=fixtures[-1]
        restart_results=restarted.process(deepcopy(last),now_ms=utc_ms(last['generatedAt']))
        require(len(receiver.received)==received_before,'New worker instance repeated a result')
        cases.append({'case':'new_worker_same_mock_keeps_idempotency','passed':True,
                      'statuses':dict(Counter(r['status'] for r in restart_results))})
        sample=receiver.received[0]
        base=deepcopy(fixtures[0]);base['items']=[deepcopy(fixtures[0]['items'][0])]
        def check_no_signal(name,payload,now,expected):
            sink=MockReceiver();w=worker_for(sink)
            with patch.object(predictor,'predict_window',side_effect=AssertionError('Model must not run for this input')) as call:
                results=w.process(payload,now_ms=now)
            require(not call.called,name+': model ran before validation')
            require(not sink.received,name+': unexpected model result')
            require([r['status'] for r in results]==expected,name+': wrong diagnostic status')
            require(all('direction' not in r for r in results),name+': diagnostic contains a direction')
            cases.append({'case':name,'passed':True,'statuses':expected,'received':0})
        now=utc_ms(base['generatedAt']);end=base['items'][0]['windowEndTimestamp']
        empty=deepcopy(base);empty['items']=[];check_no_signal('empty_source',empty,now,[])
        warm=deepcopy(base);warm['items'][0].update(state='WARMUP',pointsCollected=20)
        check_no_signal('source_not_ready',warm,now,['WARMUP'])
        stale=deepcopy(base);stale_now=end+16*MINUTE_MS;stale['generatedAt']=iso(stale_now)
        check_no_signal('stale_window',stale,stale_now,['STALE'])
        opened=deepcopy(base);open_now=end+30_000;opened['generatedAt']=iso(open_now)
        check_no_signal('last_candle_not_closed',opened,open_now,['WARMUP'])
        for name,mutate in [
            ('invalid_shape',lambda item:item['features'].pop()),
            ('nonfinite_features',lambda item:item['features'][0].__setitem__(1,float('nan'))),
            ('invalid_ohlc',lambda item:item['features'][0].__setitem__(2,0.)),
        ]:
            bad=deepcopy(base);mutate(bad['items'][0]);check_no_signal(name,bad,now,['ERROR'])
        gap=deepcopy(base);item=gap['items'][0]
        item['timestamps']=[item['windowStartTimestamp']+i*MINUTE_MS for i in range(64)]
        item['timestamps'][30]+=MINUTE_MS
        check_no_signal('explicit_timestamp_gap',gap,now,['ERROR'])
        for name,mutate in [
            ('wrong_contract_version',lambda payload:payload.__setitem__('contractVersion','unsupported')),
            ('wrong_feature_order',lambda payload:payload['featureColumns'].reverse()),
            ('duplicate_symbols_in_envelope',lambda payload:payload['items'].append(deepcopy(payload['items'][0]))),
        ]:
            bad=deepcopy(base);mutate(bad);sink=MockReceiver();w=worker_for(sink)
            with patch.object(predictor,'predict_window') as call:
                try:w.process(bad,now_ms=now)
                except ContractError:pass
                else:raise AssertionError(name+': invalid envelope accepted')
            require(not call.called and not sink.received,name+': result created for invalid envelope')
            cases.append({'case':name,'passed':True,'received':0})
        sink=MockReceiver();w=worker_for(sink)
        require(w.process(deepcopy(base),now_ms=now)[0]['status']=='READY','Initial closed-window result missing')
        changed=deepcopy(base);changed['items'][0]['features'][-1][5]+=1.
        rejected=w.process(changed,now_ms=now)
        require(rejected[0]['status']=='ERROR' and len(sink.received)==1,'Changed closed window accepted')
        cases.append({'case':'changed_closed_window_rejected','passed':True,'received':1})
        sink=MockReceiver();w=worker_for(sink)
        with patch.object(predictor,'predict_window',side_effect=RuntimeError('test inference failure')):
            results=w.process(deepcopy(base),now_ms=now)
        require(results[0]['status']=='ERROR' and 'direction' not in results[0] and not sink.received,'Model error created a result')
        cases.append({'case':'model_error_no_signal','passed':True,'received':0})
        report['models'][model_id]={'modelName':predictor.config['model_name'],'modelVersion':predictor.config['model_version'],'bundleId':bundle,
             'cases':cases,'receivedUnique':received_before,'samplePayload':sample}
    require(all(digest(ROOT/path)==value for path,value in hashes.items()),'A frozen file changed during integration check')
    report['status']='OK'
    report['passedCases']=sum(len(m['cases']) for m in report['models'].values())
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True,help='New JSON report file; never overwritten')
    args=parser.parse_args()
    if args.output.exists():parser.error('Output report already exists; select a new filename')
    # Block accidental external calls or use of an attached persistence service.
    with patch('requests.sessions.Session.request',side_effect=AssertionError('Network forbidden in fixture acceptance check')),\
         patch('src.service.state.StateStore',side_effect=AssertionError('Persistent services forbidden in mock acceptance check')):
        report=run_check()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status':report['status'],'models':len(report['models']),'passedCases':report['passedCases'],'report':str(args.output)},ensure_ascii=False))


if __name__=='__main__':main()
