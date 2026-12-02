import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from quality import evaluate, valid_forecast  # noqa: E402
from workloads import CONTEXTS, HORIZONS, perf_inputs, synthetic  # noqa: E402


class EvalTests(unittest.TestCase):
    def test_performance_workload_covers_contract_grid(self):
        workloads = list(perf_inputs())
        assert len(workloads) == len(CONTEXTS) * len(HORIZONS) * 2
        assert {(len(c['history']), c['horizon']) for c in workloads} == {
            (n, h) for n in CONTEXTS for h in HORIZONS}
        assert any(len(c['history']) % 16 for c in synthetic('development'))

    def test_fidelity_and_forecast_quality_are_independent(self):
        case = {'id': 'tiny-test', 'category': 'observed', 'history': [0, 1] * 8,
                'horizon': 2, 'actual': [0, 1], 'lag': 1, 'reference': [[-.1, .1, .3], [.7, 1.1, 1.2]]}
        ok = evaluate([case], {case['id']: case['reference']})
        self.assertTrue(ok['passed'])
        self.assertEqual(ok['outcomes']['aggregate']['relative_degradation']['wql'], 0)
        close_but_worse = [[-.1, .11, .3], [.7, 1.11, 1.2]]
        bad = evaluate([case], {case['id']: close_but_worse})
        self.assertFalse(bad['passed'])
        self.assertIn('mase', ' '.join(bad['failures']))
        self.assertLess(bad['fidelity'][0]['mean'], .2)

    def test_malformed_quantiles_are_never_scored_as_zero_loss(self):
        for invalid in (None, [[.1]], [[.1, float('nan'), .3]], [[.1, True, .3]]):
            self.assertFalse(valid_forecast(invalid, 1))

    def test_zero_denominators_are_reported(self):
        case = {'id': 'zero', 'category': 'observed', 'history': [0] * 16, 'horizon': 1,
                'actual': [0], 'lag': 1, 'reference': [[0, 0, 0]]}
        result = evaluate([case], {'zero': [[0, 0, 0]]})
        stats = result['outcomes']['aggregate']['candidate']
        self.assertTrue(result['passed'])
        self.assertIsNone(stats['wql'])
        self.assertIsNone(stats['mase'])
        self.assertEqual(stats['mase_excluded_zero_scale'], 1)
        self.assertFalse(evaluate([case], {'zero': [[0, 1e-9, 1e-9]]})['passed'])
