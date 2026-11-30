"""Conditional scoring at fixed or exactly shared observed human-accuracy levels."""
from fractions import Fraction
import math

import numpy as np

from .probabilities import CATEGORIES, load_predictions
from .scoring import Scorer, METRICS


def batched_metrics(logp, scorer, ws, wo):
    """The accepted vectorized implementation of Scorer.metrics, in float64."""
    choice = logp.argmax(axis=2)
    model_ok = choice[:, scorer.ts] == scorer.truth[None, :]
    human_ok = scorer.response == scorer.truth
    both = (~model_ok) & (~human_ok[None, :])
    same = both & (choice[:, scorer.ts] == scorer.response[None, :])
    nll = -logp[:, scorer.ts, scorer.response]
    b, a, g = len(ws), len(logp), scorer.ng
    weights = ws[:, scorer.ts] * wo[:, scorer.to]
    total = weights.sum(axis=1)
    answer = np.full((b, a, 4), np.nan)
    np.divide(weights @ nll.T, total[:, None], out=answer[:, :, 0], where=total[:, None] > 0)
    flat = (np.arange(b)[:, None] * g + scorer.g[None, :]).ravel()
    mass = np.bincount(flat, weights=weights.ravel(), minlength=b*g).reshape(b, g)

    def group_mean(values):
        num = np.bincount(flat, weights=(weights * values[None, :]).ravel(), minlength=b*g).reshape(b, g)
        result = np.zeros_like(num)
        np.divide(num, mass, out=result, where=mass > 0)
        return result

    good = (mass > 0) & (wo[:, scorer.go] > 0)
    kw = wo[:, scorer.go] * good
    pb = group_mean(human_ok)
    for j in range(a):
        pa = group_mean(model_ok[j])
        observed = group_mean(model_ok[j] == human_ok)
        expected = pa*pb + (1-pa)*(1-pb)
        kappa = np.ones_like(mass)
        np.divide(observed-expected, 1-expected, out=kappa, where=good & (observed != 1))
        denom = kw.sum(axis=1)
        np.divide((kappa*kw).sum(axis=1), denom, out=answer[:, j, 1], where=denom > 0)
    denom = weights @ both.T
    np.divide(weights @ same.T, denom, out=answer[:, :, 2], where=denom > 0)
    denom = ws.sum(axis=1)
    np.divide(ws @ (choice == scorer.stimulus_truth[None, :]).T, denom[:, None],
              out=answer[:, :, 3], where=denom[:, None] > 0)
    return answer


def accuracy_rates(items):
    return [Fraction(row['counts'][CATEGORIES.index(row['category'])], row['n']) for row in items]


def grouped_indices(bundle, protocol_name, grouping, reference_protocol=None):
    protocol = bundle.protocol(protocol_name)
    if protocol['prediction_unit'] != 'stimulus':
        raise ValueError('Human-accuracy grouping uses stimulus-level protocols')
    ids, trials, items = bundle.evaluation_rows(protocol)
    rates = accuracy_rates(items)
    if grouping == 'shared-exact':
        if reference_protocol is None:
            raise ValueError('shared-exact requires --reference-protocol')
        reference = bundle.protocol(reference_protocol)
        if reference['prediction_unit'] != 'stimulus':
            raise ValueError('The reference protocol must use stimulus-level predictions')
        _, _, reference_items = bundle.evaluation_rows(reference)
        shared = sorted(set(rates) & set(accuracy_rates(reference_items)))
        levels = {f'{rate.numerator}/{rate.denominator}': np.asarray(
                  [i for i, value in enumerate(rates) if value == rate], dtype=np.int64) for rate in shared}
    elif grouping == 'coarse':
        labels = ('[0,0.25)', '[0.25,0.50)', '[0.50,0.75)', '[0.75,1]')
        assignment = [min(4*rate.numerator // rate.denominator, 3) for rate in rates]
        levels = {label: np.asarray([i for i, value in enumerate(assignment) if value == j], dtype=np.int64)
                  for j, label in enumerate(labels)}
    else:
        raise ValueError('Unknown human-accuracy grouping')
    return protocol, ids, trials, items, rates, levels


def summarize(point, draws):
    valid = np.isfinite(draws)
    return {'point': float(point) if math.isfinite(point) else None,
            'ci95': np.percentile(draws, [2.5, 97.5]).tolist() if len(draws) and valid.all() else None,
            'bootstrap_draws': len(draws), 'undefined_draws': int((~valid).sum())}


def evaluate_grouped(bundle, protocol_name, predictions, comparisons=(), grouping='shared-exact',
                     reference_protocol=None, intervals=True):
    protocol, ids, trials, items, rates, levels = grouped_indices(
        bundle, protocol_name, grouping, reference_protocol)
    arrays, coverage = {}, {}
    for arm, path in predictions.items():
        arrays[arm], coverage[arm] = load_predictions(path, ids)
    arms = list(arrays)
    base = Scorer(trials, items, 'stimulus')
    plan = bundle.sampling(protocol)
    if plan['stimuli'].tolist() != ids or plan['observers'].tolist() != base.observers:
        raise ValueError('The resampling plan does not match the protocol')
    observer_at = {observer: i for i, observer in enumerate(base.observers)}
    groups = {}
    draw_count = len(plan['group_weights']) if intervals else 0
    for level, index in levels.items():
        selected = [items[i] for i in index]
        allowed = {row['id'] for row in selected}
        tt = [row for row in trials if row['stimulus'] in allowed]
        if len(index):
            scorer = Scorer(tt, selected, 'stimulus')
            z = np.asarray([arrays[arm][index] for arm in arms], dtype=np.float64)
            point = batched_metrics(z, scorer, np.ones((1, len(index))),
                                    np.ones((1, len(scorer.observers))))[0]
            oi = np.asarray([observer_at[observer] for observer in scorer.observers])
            sg = plan['stimulus_group'][index]
            draws = np.empty((draw_count, len(arms), 4))
            for first in range(0, draw_count, 64):
                last = min(draw_count, first+64)
                ws = plan['group_weights'][first:last, sg].astype(float)
                wo = plan['observer_weights'][first:last][:, oi].astype(float)
                draws[first:last] = batched_metrics(z, scorer, ws, wo)
        else:
            point = np.full((len(arms), 4), np.nan)
            draws = np.full((draw_count, len(arms), 4), np.nan)
        result = {'images': len(index), 'trials': len(tt), 'observers': len({t['subj'] for t in tt}),
                  'observed_human_accuracy': float(sum(rates[i] for i in index)/len(index)) if len(index) else None,
                  'arms': {arm: {metric: summarize(point[j, k], draws[:, j, k])
                                 for k, metric in enumerate(METRICS)} for j, arm in enumerate(arms)},
                  'contrasts': {}}
        for left, right in comparisons:
            li, ri = arms.index(left), arms.index(right)
            result['contrasts'][left+'__minus__'+right] = {
                metric: summarize(point[li, k]-point[ri, k], draws[:, li, k]-draws[:, ri, k])
                for k, metric in enumerate(METRICS)}
        groups[level] = result
    return {'protocol': protocol_name, 'reference_protocol': reference_protocol, 'grouping': grouping,
            'point_only': not intervals, 'prediction_unit': 'stimulus', 'groups': groups, 'coverage': coverage,
            'all_protocol_images': len(items), 'grouped_images': sum(len(index) for index in levels.values()),
            'bootstrap_draws': draw_count, 'accuracy_aggregation': protocol['accuracy_aggregation'],
            'undefined_policy': 'Any undefined draw gives a null interval; no invalid draw is discarded',
            'scope': 'Equal observed human accuracy is not equal latent difficulty; groups are fixed during resampling'}
