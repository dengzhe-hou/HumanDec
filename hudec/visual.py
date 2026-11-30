"""Three fixed image-input views and paired decision-checkpoint comparisons."""
from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np

from .diagnostics import batched_metrics, summarize
from .probabilities import load_predictions
from .scoring import Scorer, METRICS

VIEWS = ('original', 'same_class_swap', 'no_visual')
ROLES = ('before_base', 'before_decision', 'after_base', 'after_decision')


def visual_requests(bundle, protocol_name, image_roots, view):
    """Keep the response target fixed while changing only the requested image view."""
    if view not in VIEWS:
        raise ValueError('Unknown visual input view')
    protocol = bundle.protocol(protocol_name)
    if protocol['prediction_unit'] != 'stimulus':
        raise ValueError('Visual input diagnostics require a stimulus-level protocol')
    items, _ = bundle.dataset(protocol['dataset'])
    mapping = None
    if view == 'same_class_swap':
        mapping = json.loads((bundle.root/'visual_inputs/donor_maps'/(protocol_name+'.json')).read_text())
        if [r['id'] for r in mapping['mapping']] != protocol['test_ids']:
            raise ValueError('Donor mapping does not match the fixed target IDs')
        mapping = {r['id']: r['donor_id'] for r in mapping['mapping']}
    for row in bundle.requests(protocol_name, image_roots):
        row['input_view'] = view
        row['response_target_id'] = row['id']
        row['input_image_id'] = mapping[row['id']] if mapping is not None else row['id']
        if mapping is not None:
            row['request']['images'] = [str(Path(image_roots[protocol['dataset']])/items[mapping[row['id']]]['image_path'])]
        if view == 'no_visual':
            row['model_intervention'] = 'zero_fused_visual_token_embeddings'
        yield row


@contextmanager
def zero_visual_content(model):
    captured = {}
    language = model.get_submodule('model.language_model')

    def capture(module, args, kwargs):
        ids = kwargs['input_ids']
        captured['mask'] = ids == model.config.image_token_id
        if not bool(captured['mask'].any()):
            raise ValueError('No visual placeholder tokens in this supported image request')

    def intervene(module, args, kwargs):
        embeddings = kwargs['inputs_embeds']
        mask = captured['mask']
        if embeddings.shape[:2] != mask.shape:
            raise ValueError('Fused visual positions and embeddings differ')
        captured['calls'] = captured.get('calls', 0) + 1
        captured['visual_tokens'] = mask.sum(-1).tolist()
        return args, {**kwargs, 'inputs_embeds': embeddings.masked_fill(mask[..., None], 0)}

    hooks = [model.register_forward_pre_hook(capture, with_kwargs=True),
             language.register_forward_pre_hook(intervene, with_kwargs=True)]
    try:
        yield captured
        if captured.get('calls') != 1:
            raise ValueError('Expected one uncached forward pass in the visual intervention')
    finally:
        for hook in hooks:
            hook.remove()


def evaluate_visual_views(bundle, protocol_name, predictions, intervals=True):
    """Score every view and directly paired changes with the existing four metrics.

    predictions maps each of the three views to four pre/post checkpoint roles.
    Optional correct_base and correct_decision must be supplied together in all views.
    File paths are relative to the bundle root, or absolute for user predictions.
    """
    if set(predictions) != set(VIEWS):
        raise ValueError('Supply original, same_class_swap, and no_visual predictions')
    roles = set(predictions['original'])
    if roles not in (set(ROLES), set(ROLES)|{'correct_base', 'correct_decision'}):
        raise ValueError('Supply four pre/post roles and optionally both correct-label controls')
    if any(set(predictions[v]) != roles for v in VIEWS):
        raise ValueError('All views must contain the same checkpoint roles')
    ordered_roles = list(ROLES)+(['correct_base', 'correct_decision'] if 'correct_base' in roles else [])
    protocol = bundle.protocol(protocol_name)
    if protocol['prediction_unit'] != 'stimulus':
        raise ValueError('Visual comparisons require stimulus-level predictions')
    ids, trials, items = bundle.evaluation_rows(protocol)
    scorer = Scorer(trials, items, 'stimulus')
    plan = bundle.sampling(protocol)
    if plan['stimuli'].tolist() != ids or plan['observers'].tolist() != scorer.observers:
        raise ValueError('Resampling plan does not match the protocol')
    names = [view+'/'+role for view in VIEWS for role in ordered_roles]
    loaded = [load_predictions(bundle.root/Path(predictions[view][role]), ids)
              for view in VIEWS for role in ordered_roles]
    values = np.asarray([p[0] for p in loaded], dtype=np.float64)
    points = batched_metrics(values, scorer, np.ones((1, len(items))),
                             np.ones((1, len(scorer.observers))))[0]
    count = len(plan['group_weights']) if intervals else 0
    draws = np.empty((count, len(names), 4))
    for first in range(0, count, 64):
        last = min(count, first+64)
        ws = plan['group_weights'][first:last, plan['stimulus_group']].astype(float)
        wo = plan['observer_weights'][first:last].astype(float)
        draws[first:last] = batched_metrics(values, scorer, ws, wo)
    index = {name: j for j, name in enumerate(names)}
    arms = {name: {metric: summarize(points[j, k], draws[:, j, k])
                   for k, metric in enumerate(METRICS)} for j, name in enumerate(names)}
    contrasts = {}
    definitions = {}
    for view in VIEWS:
        def term(role, coefficient):
            return (view+'/'+role, coefficient)
        current = {'pre_gap': [term('before_decision', 1), term('before_base', -1)],
                   'post_gap': [term('after_decision', 1), term('after_base', -1)],
                   'adaptation_change': [term('after_decision', 1), term('after_base', -1),
                                         term('before_decision', -1), term('before_base', 1)]}
        if 'correct_base' in roles:
            current['human_minus_correct_change'] = [term('after_decision', 1), term('after_base', -1),
                                                     term('correct_decision', -1), term('correct_base', 1)]
        for label, terms in current.items():
            definitions[view+'/'+label] = terms
    for view in VIEWS[1:]:
        for label in ('pre_gap', 'post_gap', 'adaptation_change'):
            definitions[view+'_minus_original/'+label] = definitions[view+'/'+label]+[
                (arm, -coef) for arm, coef in definitions['original/'+label]]
        for role in ordered_roles:
            definitions[view+'_minus_original/'+role] = [(view+'/'+role, 1), ('original/'+role, -1)]
    for label, terms in definitions.items():
        point = sum(c*points[index[arm]] for arm, c in terms)
        samples = sum(c*draws[:, index[arm]] for arm, c in terms)
        contrasts[label] = {metric: summarize(point[k], samples[:, k]) for k, metric in enumerate(METRICS)}
    return dict(protocol=protocol_name, point_only=not intervals, images=len(items), trials=len(trials),
                observers=len(scorer.observers), views=list(VIEWS), bootstrap_draws=count,
                accuracy_aggregation=protocol['accuracy_aggregation'], arms=arms, contrasts=contrasts,
                terms=definitions, coverage={name: p[1] for name, p in zip(names, loaded)},
                formula='adaptation_change = (after_decision-after_base)-(before_decision-before_base)',
                interval_scope='Paired stimulus and observer draws, conditional on recorded training seeds and fixed source calibration',
                undefined_policy='Any undefined draw gives a null interval; no invalid draws are discarded',
                targets='Original-image human responses remain the target in all three views',
                interpretation='Input dependence diagnostic; no new training, causal mechanism identification, or target fitting')
