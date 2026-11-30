"""Original four metrics and fixed, paired observer/stimulus bootstrap plans."""
import math

import numpy as np

from .probabilities import CATEGORIES, load_predictions

METRICS = ("nll", "kappa", "wrong_label", "accuracy")


class Scorer:
    def __init__(self, trials, items, prediction_unit):
        self.items = items
        self.stimuli = [row["id"] for row in items]
        self.observers = sorted({row["subj"] for row in trials})
        self.conditions = sorted({row["condition"] for row in trials})
        si = {key: i for i, key in enumerate(self.stimuli)}
        oi = {key: i for i, key in enumerate(self.observers)}
        ci = {key: i for i, key in enumerate(self.conditions)}
        self.ts = np.asarray([si[row["stimulus"]] for row in trials])
        self.to = np.asarray([oi[row["subj"]] for row in trials])
        self.tc = np.asarray([ci[row["condition"]] for row in trials])
        self.response = np.asarray([CATEGORIES.index(row["response"]) for row in trials])
        self.truth = np.asarray([CATEGORIES.index(row["category"]) for row in trials])
        self.stimulus_truth = np.asarray([CATEGORIES.index(row["category"]) for row in items])
        self.g = self.to * len(ci) + self.tc
        self.ng = len(oi) * len(ci)
        self.go = np.repeat(np.arange(len(oi)), len(ci))
        self.prediction_unit = prediction_unit

    def metrics(self, logp, ws, wo):
        w = ws[self.ts] * wo[self.to]
        if self.prediction_unit == "stimulus":
            trial_logp = logp[self.ts]
            choice = logp.argmax(1)[self.ts]
        else:
            trial_logp = logp
            choice = logp.argmax(1)
        model_ok = choice == self.truth
        human_ok = self.response == self.truth
        both = w * (~model_ok) * (~human_ok)
        mass = np.bincount(self.g, weights=w, minlength=self.ng)
        good = (mass > 0) & (wo[self.go] > 0)

        def mean(values):
            out = np.zeros(self.ng)
            np.divide(np.bincount(self.g, weights=w * values, minlength=self.ng),
                      mass, out=out, where=mass > 0)
            return out

        pa, pb, observed = mean(model_ok), mean(human_ok), mean(model_ok == human_ok)
        expected = pa * pb + (1 - pa) * (1 - pb)
        kappa = np.ones(self.ng)
        np.divide(observed - expected, 1 - expected, out=kappa, where=good & (observed != 1))
        kw = wo[self.go] * good
        if self.prediction_unit == "stimulus":
            accuracy = (ws * (logp.argmax(1) == self.stimulus_truth)).sum() / ws.sum()
        else:
            # User approved2026-11-08: average observers within each image, then images.
            image_mass = np.bincount(self.ts, weights=wo[self.to], minlength=len(ws))
            image_correct = np.zeros(len(ws))
            np.divide(np.bincount(self.ts, weights=wo[self.to] * model_ok, minlength=len(ws)),
                      image_mass, out=image_correct, where=image_mass > 0)
            active_weights = ws * (image_mass > 0)
            accuracy = ((active_weights * image_correct).sum() / active_weights.sum()
                        if active_weights.sum() else float("nan"))
        return dict(nll=float(-(w * trial_logp[np.arange(len(w)), self.response]).sum() / w.sum())
                    if w.sum() else float("nan"),
                    kappa=float((kappa * kw).sum() / kw.sum()) if kw.sum() else float("nan"),
                    wrong_label=float((both * (choice == self.response)).sum() / both.sum())
                    if both.sum() else float("nan"), accuracy=float(accuracy))


def evaluate(bundle, protocol_name, predictions, comparisons=(), intervals=True):
    """predictions maps arm names to files; contrasts are left minus right, paired."""
    protocol = bundle.protocol(protocol_name)
    ids, trials, items = bundle.evaluation_rows(protocol)
    scorer = Scorer(trials, items, protocol["prediction_unit"])
    arrays, coverage = {}, {}
    for name, path in predictions.items():
        arrays[name], coverage[name] = load_predictions(path, ids)
    ones_s, ones_o = np.ones(len(items)), np.ones(len(scorer.observers))
    point = {name: scorer.metrics(logp, ones_s, ones_o) for name, logp in arrays.items()}
    contrast_points = {left + "__minus__" + right: {m: point[left][m]-point[right][m] for m in METRICS}
                       for left, right in comparisons}
    arm_draws = {name: {m: [] for m in METRICS} for name in arrays}
    difference_draws = {name: {m: [] for m in METRICS} for name in contrast_points}
    if intervals:
        plan = bundle.sampling(protocol)
        if plan["stimuli"].tolist() != scorer.stimuli or plan["observers"].tolist() != scorer.observers:
            raise ValueError("Resampling plan does not match the protocol's stimuli and observers")
        for group_w, wo in zip(plan["group_weights"], plan["observer_weights"]):
            ws = group_w[plan["stimulus_group"]].astype(float)
            sample = {name: scorer.metrics(logp, ws, wo.astype(float)) for name, logp in arrays.items()}
            for name in arrays:
                for m in METRICS:
                    arm_draws[name][m].append(sample[name][m])
            for left, right in comparisons:
                name = left + "__minus__" + right
                for m in METRICS:
                    difference_draws[name][m].append(sample[left][m]-sample[right][m])

    def summarize(values, draws):
        result = {}
        for metric in METRICS:
            value = values[metric]
            sample = np.asarray(draws[metric])
            valid = np.isfinite(sample)
            ci = np.percentile(sample, [2.5, 97.5]).tolist() if len(sample) and valid.all() else None
            result[metric] = dict(point=value if math.isfinite(value) else None, ci95=ci,
                                  bootstrap_draws=len(sample), undefined_draws=int((~valid).sum()))
        return result

    return dict(protocol=protocol_name, prediction_unit=protocol["prediction_unit"],
                trials=len(trials), stimuli=len(items), observers=len(scorer.observers),
                bootstrap=protocol["bootstrap"] if intervals else None,
                accuracy_aggregation=protocol["accuracy_aggregation"],
                coverage=coverage,
                arms={name: summarize(value, arm_draws[name]) for name, value in point.items()},
                contrasts={name: summarize(value, difference_draws[name]) for name, value in contrast_points.items()},
                undefined_policy="Undefined point or any undefined bootstrap draw gives null; no invalid draws are dropped")
