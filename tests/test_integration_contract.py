"""Acceptance slice uses real frozen direction models and a validating mock."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from src.service.integration_check import run_check
from src.service.mock_receiver import MockReceiver, validate_result
from src.service.state import StateConflict


class IntegrationContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch('requests.sessions.Session.request',side_effect=AssertionError('External calls forbidden')),\
             patch('src.service.state.StateStore',side_effect=AssertionError('Persistent services forbidden')):
            cls.report=run_check()
        cls.payload=cls.report['models']['lightgbm']['samplePayload']

    def test_fixture_real_models_and_mock_cover_all_required_cases(self):
        self.assertEqual(self.report['status'],'OK')
        self.assertEqual(self.report['passedCases'],32)
        self.assertEqual(self.report['models']['lightgbm']['receivedUnique'],13)
        self.assertEqual(self.report['models']['cnn65']['receivedUnique'],11)
        for model in self.report['models'].values():
            self.assertTrue(all(c['passed'] for c in model['cases']))
            validate_result(model['samplePayload'])

    def test_receiver_rejects_invalid_output_contract(self):
        mutations=[
            lambda p:p.__setitem__('schemaVersion','unsupported'),
            lambda p:p.__setitem__('direction',2),
            lambda p:p.__setitem__('confidence',-1),
            lambda p:p['probabilities'].__setitem__('0',2),
            lambda p:p.__setitem__('windowCloseTimestamp',p['windowEndTimestamp']),
            lambda p:p.__setitem__('processingId','wrong'),
            lambda p:p.__setitem__('rating',1),
        ]
        for i,mutate in enumerate(mutations):
            with self.subTest(case=i):
                bad=deepcopy(self.payload);mutate(bad)
                with self.assertRaises(ValueError):validate_result(bad)

    def test_mock_rejects_direct_duplicate_delivery(self):
        sink=MockReceiver();p=self.payload
        args=(p['bundleId'],p['symbol'],p['windowEndTimestamp'],'input-fingerprint',p)
        sink.save_prediction(*args)
        with self.assertRaises(StateConflict):sink.save_prediction(*args)
        self.assertEqual(len(sink.received),1)

    def test_failed_receiver_transaction_does_not_keep_partial_result(self):
        sink=MockReceiver();p=self.payload
        with self.assertRaises(RuntimeError):
            with sink.transaction():
                sink.save_prediction(p['bundleId'],p['symbol'],p['windowEndTimestamp'],'input-fingerprint',p)
                raise RuntimeError('Controlled receiver failure')
        self.assertEqual(sink.received,[])


if __name__=='__main__':unittest.main()
