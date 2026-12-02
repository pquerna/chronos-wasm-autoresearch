"""Independent fidelity and realized-outcome gates for P0 evaluation v1."""
import math
import statistics
from collections import defaultdict

from workloads import QUANTILES


def valid_forecast(values, horizon):
    return isinstance(values, list) and len(values) == horizon and all(
        isinstance(row, list) and len(row) == len(QUANTILES) and all(
            type(x) in (float, int) and math.isfinite(x) for x in row) for row in values)


def percentile(values, p):
    return sorted(values)[math.ceil(len(values) * p) - 1]


def score(rows):
    pinball = target_sum = 0.0
    median_scaled = []
    hits = [0] * len(QUANTILES)
    covered = crossed = points = 0
    leads = defaultdict(lambda: [0.0, 0])
    for case, predictions in rows:
        actual = case['actual']
        history = case['history']
        lag = case['lag'] if case['lag'] < len(history) else 1
        scale = statistics.mean(abs(a - b) for a, b in zip(history[lag:], history))
        if scale:
            median_scaled.append(statistics.mean(abs(y - p[1]) for y, p in zip(actual, predictions)) / scale)
        for t, (truth, ps) in enumerate(zip(actual, predictions)):
            target_sum += abs(truth)
            loss = 0.0
            for q, prediction in zip(QUANTILES, ps):
                error = truth - prediction
                loss += max(q * error, (q - 1) * error)
            pinball += loss
            leads[t + 1][0] += loss * 2 / len(QUANTILES)
            leads[t + 1][1] += 1
            for i, prediction in enumerate(ps):
                hits[i] += truth <= prediction
            covered += ps[0] <= truth <= ps[-1]
            crossed += ps[0] > ps[1] or ps[1] > ps[-1]
            points += 1
    return {
        'wql': 2 * pinball / (len(QUANTILES) * target_sum) if target_sum else None,
        'mean_pinball': pinball / (len(QUANTILES) * points),
        'mase': statistics.mean(median_scaled) if median_scaled else None,
        'mase_excluded_zero_scale': len(rows) - len(median_scaled),
        'interval_coverage': covered / points, 'crossing_rate': crossed / points,
        'calibration': [n / points for n in hits], 'series': len(rows), 'points': points,
        'lead_mean_quantile_loss': {t: loss / n for t, (loss, n) in leads.items()},
    }


def compare(outcome, failures, category, limit):
    ref, new = outcome['reference'], outcome['candidate']
    outcome['relative_degradation'] = {}
    for key in ('wql', 'mase'):
        basis = key
        if ref[key] is None:
            if key == 'mase':
                continue  # Report how many series lacked a MASE denominator.
            basis = 'mean_pinball'  # All truth values zero: use unscaled loss.
        delta = new[basis] - ref[basis]
        relative = delta / ref[basis] if ref[basis] else (0.0 if delta <= 0 else None)
        outcome['relative_degradation'][key] = relative
        if relative is None or relative > limit:
            failures.append(f'{category}: {key} exceeds {limit:.0%} relative degradation')
    increase = abs(new['interval_coverage'] - .8) - abs(ref['interval_coverage'] - .8)
    outcome['additional_interval_coverage_error'] = increase
    if category == 'aggregate' and increase > .02 + 1e-12:
        failures.append('aggregate: additional interval coverage error exceeds 2 percentage points')


def evaluate(cases, forecasts):
    failures = []
    by_category = defaultdict(list)
    fidelity = []
    for case in cases:
        key = case['id']
        reference = case['reference']
        values = forecasts.get(key)
        if not valid_forecast(reference, case['horizon']) or not valid_forecast(values, case['horizon']):
            failures.append(f'{key}: missing, malformed, or nonfinite forecast')
            continue
        center = statistics.mean(case['history'])
        variance = statistics.mean((v - center) ** 2 for v in case['history'])
        scale = math.sqrt(variance) if variance else 1e-5
        errors = [abs(x - y) / scale for pred, ref in zip(values, reference) for x, y in zip(pred, ref)]
        fidelity.append({'id': key, 'mean': statistics.mean(errors), 'max': max(errors), 'p95': percentile(errors, .95)})
        if fidelity[-1]['mean'] > .20 or fidelity[-1]['max'] > 1.0:
            failures.append(f'{key}: scale-normalized reference deviation exceeds .20 mean or 1.0 max')
        if 'actual' in case:
            by_category[case['category']].append((case, values))
            by_category['aggregate'].append((case, values))
    if not fidelity or not by_category:
        failures.append('missing fidelity or realized-outcome evidence')
    outcomes = {}
    for category, rows in by_category.items():
        outcomes[category] = {'reference': score([(case, case['reference']) for case, _ in rows]), 'candidate': score(rows)}
        if category == 'aggregate' or len(rows) >= 12:
            compare(outcomes[category], failures, category, .02 if category == 'aggregate' else .05)
    return {'passed': not failures, 'failures': failures, 'fidelity': fidelity, 'outcomes': outcomes}
