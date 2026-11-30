"""Score four cached prediction files with the original paired resampling plan."""
import argparse
import json
from pathlib import Path

import numpy as np

from hudec.bundle import Bundle
from hudec.diagnostics import batched_metrics, summarize
from hudec.probabilities import load_predictions
from hudec.scoring import Scorer, METRICS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--protocol', required=True)
    for name in ('before-base', 'before-decision', 'after-base', 'after-decision'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    bundle = Bundle(args.bundle)
    protocol = bundle.protocol(args.protocol)
    if protocol['prediction_unit'] != 'stimulus':
        raise ValueError('This example compares population models with stimulus-level predictions')
    ids, trials, items = bundle.evaluation_rows(protocol)
    scorer = Scorer(trials, items, 'stimulus')
    plan = bundle.sampling(protocol)
    if plan['stimuli'].tolist() != scorer.stimuli or plan['observers'].tolist() != scorer.observers:
        raise ValueError('Resampling plan does not match the protocol')
    arm_names = ('before_base', 'before_decision', 'after_base', 'after_decision')
    paths = [getattr(args, key) for key in arm_names]
    loaded = [load_predictions(path, ids) for path in paths]
    z = np.asarray([value[0] for value in loaded], dtype=np.float64)
    points = batched_metrics(z, scorer, np.ones((1, len(items))),
                             np.ones((1, len(scorer.observers))))[0]
    draws = np.empty((len(plan['group_weights']), 4, 4), dtype=np.float64)
    for first in range(0, len(draws), 64):
        last = min(len(draws), first + 64)
        ws = plan['group_weights'][first:last, plan['stimulus_group']].astype(float)
        wo = plan['observer_weights'][first:last].astype(float)
        draws[first:last] = batched_metrics(z, scorer, ws, wo)
    pre_point, post_point = points[1]-points[0], points[3]-points[2]
    pre_draws, post_draws = draws[:, 1]-draws[:, 0], draws[:, 3]-draws[:, 2]
    report = {'protocol': args.protocol, 'stimuli': len(items), 'trials': len(trials),
              'observers': len(scorer.observers), 'bootstrap': protocol['bootstrap'],
              'formula': '(after_decision - after_base) - (before_decision - before_base)',
              'accuracy_aggregation': protocol['accuracy_aggregation'],
              'coverage': {name: value[1] for name, value in zip(arm_names, loaded)},
              'arms': {name: {metric: summarize(points[j, k], draws[:, j, k])
                              for k, metric in enumerate(METRICS)} for j, name in enumerate(arm_names)},
              'pre_gap': {metric: summarize(pre_point[k], pre_draws[:, k]) for k, metric in enumerate(METRICS)},
              'post_gap': {metric: summarize(post_point[k], post_draws[:, k]) for k, metric in enumerate(METRICS)},
              'adaptation_change': {metric: summarize(post_point[k]-pre_point[k], post_draws[:, k]-pre_draws[:, k])
                                    for k, metric in enumerate(METRICS)},
              'base_adaptation': {metric: summarize(points[2, k]-points[0, k], draws[:, 2, k]-draws[:, 0, k])
                                  for k, metric in enumerate(METRICS)},
              'decision_adaptation': {metric: summarize(points[3, k]-points[1, k], draws[:, 3, k]-draws[:, 1, k])
                                      for k, metric in enumerate(METRICS)},
              'calibration': 'Input probabilities must follow their fixed source-validation readout; no fitting is done here',
              'interpretation': 'Positive NLL change reduces the decision-minus-base relative advantage; for other metrics the direction reverses',
              'scope': 'A standard paired contrast, not a new training method or causal identification of a post-training mechanism'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(str(args.output))


if __name__ == '__main__':
    main()
