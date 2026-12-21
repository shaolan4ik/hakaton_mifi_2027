"""External preparation/export contracts; tiny CSVs are explicitly test fixtures."""
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory,gettempdir
import unittest

from src.data.prepare_dataset import prepare
from src.models.export_lightgbm import export_bundle
from src.models.predictLightGBM import LightGBMPredictor

ROOT=Path(__file__).resolve().parents[1]


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory(prefix='ms-preparation-',dir=ROOT.parent)
        self.base=Path(self.temp.name).resolve()
        self.assertEqual(self.base.parent,ROOT.parent.resolve())
        self.assertTrue(self.base.name.startswith('ms-preparation-'))
        self.addCleanup(self.temp.cleanup)
        self.source=self.base/'source'
        for day in ['2026-10-01','2026-10-17','2026-10-23']:
            folder=self.source/day;folder.mkdir(parents=True)
            with (folder/'FIXTURE.csv').open('w',newline='',encoding='utf-8') as stream:
                writer=csv.writer(stream);writer.writerow(['timestamp','symbol','rd_value','open','high','low','close','volume','signal_barrier'])
                from datetime import datetime,timezone
                start=int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()*1000)
                for i in range(90):writer.writerow([start+i*60000,'FIXTURE',0,100+i,101+i,99+i,100+i,1,'audit-only'])

    def test_preparation_preserves_source_and_returns_ready_tables(self):
        before={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in self.source.rglob('*.csv')}
        result=prepare(self.source,self.base/'result')
        self.assertEqual(result['status'],'complete');self.assertEqual(result['rows'],270)
        self.assertEqual(before,{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in self.source.rglob('*.csv')})
        for split in ['train','val','test']:
            import gzip
            with gzip.open(self.base/f'result/ready/{split}/symbol=FIXTURE.csv.gz','rt',encoding='utf-8') as f:rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),90);self.assertEqual(rows[0]['signal_barrier'],'audit-only')
            self.assertEqual(rows[0]['close'],'100');self.assertIn('is_labeled',rows[0])
        config=json.loads((ROOT/result['cnnConfig']).read_text(encoding='utf-8'))
        self.assertFalse(Path(config['data_dir']).is_absolute())
        self.assertEqual((ROOT/config['data_dir']).resolve(),self.base/'result/ready')
        self.assertEqual(config['training']['device'],'cpu')

    def test_output_cannot_overwrite_or_be_nested_in_source(self):
        output=self.base/'existing';output.mkdir();marker=output/'keep';marker.write_text('unchanged')
        with self.assertRaises(FileExistsError):prepare(self.source,output)
        with self.assertRaises(ValueError):prepare(self.source,self.source/'nested')
        self.assertEqual(marker.read_text(),'unchanged');self.assertFalse((self.source/'nested').exists())

    def test_export_loads_with_all_feature_dependencies(self):
        model=ROOT/'deployment/lightgbm';features=json.loads((model/'FEATURE_COLS_FINAL.json').read_text(encoding='utf-8'))
        output=export_bundle(model/'lgb_12_final.txt',features,ROOT/'notebooks/Classic_ML_descision_2.ipynb',self.base/'export')
        predictor=LightGBMPredictor(output)
        self.assertEqual(predictor.engineered_features,features)
        module=(output/'features_final.py').read_text(encoding='utf-8')
        self.assertIn('def _window_features',module);self.assertIn('FEATURE_COLS_43',module)
        self.assertEqual((output/'lgb_12_final.txt').read_bytes(),(model/'lgb_12_final.txt').read_bytes())
        with self.assertRaises(FileExistsError):export_bundle(model/'lgb_12_final.txt',features,ROOT/'notebooks/Classic_ML_descision_2.ipynb',output)


if __name__=='__main__':unittest.main()
