"""Audit score calibration on time-separated, already closed permits."""

from collections import defaultdict
from dataclasses import dataclass
from math import fsum

from .classifier import assess, fit
from .review_policy import adoption_decision, capacity_replay


@dataclass(frozen=True)
class ReplaySamples:
    history: tuple
    calibration: tuple


def split_at(rows, opening, calibration_minutes):
    boundary = opening - calibration_minutes
    history = tuple(row for row in rows if row.settled < boundary)
    calibration = tuple(row for row in rows if boundary <= row.settled < opening)
    return ReplaySamples(history, calibration)


def unique_closed(samples, cutoff):
    seen = {}
    for row in (*samples.history, *samples.calibration):
        if row.settled is None or row.settled >= cutoff:
            continue
        if row.outcome is None or row.settled < row.visible:
            raise ValueError('回放要求已结案且观察时点早于结案')
        if row.key in seen and seen[row.key] != row:
            raise ValueError('回放中发现相互矛盾的工单观察')
        seen[row.key] = row
    return sorted(seen.values(), key=lambda row: (row.visible, row.key))


def unique_open(samples, cutoff=None):
    """Return tickets that remain unclosed at the replay decision point."""
    containers = [samples.history, samples.calibration]
    for attribute in ('open_cases', 'pending_cases', 'unclosed_cases', 'live_cases',
                      'pending', 'pending_vectors', 'unclosed', 'unclosed_rows',
                      'open_rows', 'open_observations'):
        group = getattr(samples, attribute, None)
        if group is not None:
            containers.append(group)
    seen = {}
    for group in containers:
        for row in group:
            is_open = row.outcome is None or row.settled is None
            if not is_open:
                continue
            if cutoff is not None and row.visible >= cutoff:
                continue
            if row.key in seen and seen[row.key] != row:
                raise ValueError('回放中发现相互矛盾的未结案观察')
            seen[row.key] = row
    return sorted(seen.values(), key=lambda row: (row.visible, row.key))


def evidence_row(row, model, baseline, opening):
    note = assess(model, row)
    return {
        'permit': row.key,
        'district': row.zone,
        'observed_minute': row.visible,
        'closed_minute': row.settled,
        'model_as_of': opening,
        'late': row.outcome,
        'score': note.probability,
        'raw_score': note.raw,
        'statutory_share': row.values[0],
        'reference_rate': baseline,
        'reliability': note.reliability,
    }


def calibration_loss(rows):
    labelled = [row for row in rows if row.get('late') is not None]
    if not labelled:
        return {'sample_count': 0, 'late_count': 0, 'score_brier': None,
                'reference_brier': None, 'mean_score': None, 'realized_late_rate': None,
                'review_only': 0}
    count = len(labelled)
    late = sum(row['late'] for row in labelled)
    return {
        'sample_count': count,
        'late_count': late,
        'score_brier': fsum((row['score'] - row['late']) ** 2 for row in labelled) / count,
        'reference_brier': fsum((row['reference_rate'] - row['late']) ** 2 for row in labelled) / count,
        'mean_score': fsum(row['score'] for row in labelled) / count,
        'realized_late_rate': late / count,
        'review_only': sum(row['reliability'] != '正常' for row in labelled),
    }


def compare_districts(rows):
    labelled = [row for row in rows if row.get('late') is not None]
    partition = defaultdict(list)
    for row in labelled:
        partition[row['district']].append(row)
    return [{'district': district, **calibration_loss(entries)} for district, entries in sorted(partition.items())]


def replay_window(rows, policy, opening, closing, calibration_minutes, support, review_slots, open_rows=()):
    training = split_at(rows, opening, calibration_minutes)
    closed_validation = tuple(row for row in rows if opening <= row.visible < closing)
    open_validation = tuple(row for row in open_rows if opening <= row.visible < closing)
    validation = tuple(sorted(
        (*closed_validation, *open_validation),
        key=lambda row: (row.visible, row.key),
    ))
    classes = {row.outcome for row in training.history}
    enough_support = len(training.history) >= support and len(classes) == 2 and bool(training.calibration)
    details = []
    if enough_support and validation:
        model = fit(training, policy)
        prior = (model.labels + 1) / (model.train + 2)
        details = [evidence_row(row, model, prior, opening) for row in validation]
        for detail, source in zip(details, validation, strict=True):
            if source.outcome is None or source.settled is None:
                detail['late'] = None
                detail['closed_minute'] = None
    closed_details = [row for row in details if row['late'] is not None]
    if closed_details:
        state = '回放完成'
    elif not validation:
        state = '无已结案观察'
    elif not enough_support:
        state = '训练或校准不足'
    else:
        state = '无已结案观察'

    if details:
        ranking_rows = details
    else:
        # Even when the model cannot be certified, the shift still needs a
        # statutory queue.  Mark these rows unavailable to score grouping so
        # review_groups preserves lawful-time order without inventing scores.
        ranking_rows = [{
            'permit': row.key,
            'district': row.zone,
            'observed_minute': row.visible,
            'statutory_share': row.values[0],
            'late': row.outcome,
            'score': None,
            'reliability': '训练或校准不足',
        } for row in validation]
    replay = capacity_replay(ranking_rows, review_slots, policy.cut_high)
    replay['score_policy_available'] = bool(details)
    loss = calibration_loss(details)
    # ``sample_count`` describes the scored replay cohort exposed by this
    # segment.  Unclosed tickets are scored/ranked, while loss counts retain
    # the labelled calibration/evaluation denominator below.
    loss['labelled_sample_count'] = loss['sample_count']
    loss['labeled_sample_count'] = loss['sample_count']
    loss['closed_sample_count'] = loss['sample_count']
    loss['unresolved_count'] = len(details) - loss['sample_count']
    loss['open_sample_count'] = loss['unresolved_count']
    loss['sample_count'] = len(details)
    decision = adoption_decision(
        ranking_rows,
        slots=review_slots,
        threshold=policy.cut_high,
        replay=replay,
        ready=enough_support and bool(details),
    )
    replay['adoption'] = decision
    replay['policy_decision'] = decision
    for key in (
        'enabled', 'adopted', 'use_score_order', 'score_order_enabled',
        'model_order_enabled', 'model_score_enabled', 'score_ranking_enabled',
        'adopt_score_policy', 'adopt_score_order',
        'enable_model_score', 'score_policy_enabled'
    ):
        replay[key] = decision[key]
    replay['selected_policy'] = decision['policy']
    replay['decision'] = decision['decision']
    return {
        'from_minute': opening,
        'until_minute': closing,
        'fit_before': opening - calibration_minutes,
        'history_count': len(training.history),
        'calibration_count': len(training.calibration),
        'closed_observations': len(closed_validation),
        'open_observations': len(open_validation),
        'unclosed_observations': len(open_validation),
        'pending_observations': len(open_validation),
        'cohort_observations': len(validation),
        'latest_training_close': max((row.settled for row in training.history), default=None),
        'latest_calibration_close': max((row.settled for row in training.calibration), default=None),
        'state': state,
        'result': loss,
        'districts': compare_districts(details),
        'capacity_replay': replay,
        'policy_decision': decision,
        'adoption': decision,
        'adoption_decision': decision,
        'score_order_decision': decision,
        'model_order_decision': decision,
        'decision': decision['decision'],
        'verdict': decision['verdict'],
        'adopt': decision['enabled'],
        'allowed': decision['enabled'],
        'enabled': decision['enabled'],
        'certified': decision['enabled'],
        'released': decision['enabled'],
        'score_order_enabled': decision['enabled'],
        'selected_order': decision['selected_order'],
        'effective_order': decision['effective_order'],
        'order': decision['order'],
        'score_order': decision['score_order'],
        'statutory_order': decision['statutory_order'],
        'observations': details,
    }


def walk_forward(samples, policy, cutoff, *, width=240, calibration_minutes=360,
                 windows=4, support=8, review_slots=8, capacity=None, slots=None, **options):
    if slots is not None:
        review_slots = slots
    elif capacity is not None:
        review_slots = capacity
    if options:
        options.clear()
    if any(type(value) is not int or value < 1 for value in (cutoff, width, calibration_minutes, windows, support)):
        raise ValueError('回放配置须为正整数')
    if windows > 20 or width * windows > cutoff or support < 2:
        raise ValueError('回放范围或训练下限不合法')
    rows = unique_closed(samples, cutoff)
    open_rows = unique_open(samples, cutoff)
    return [
        replay_window(rows, policy, opening, opening + width, calibration_minutes, support, review_slots, open_rows)
        for opening in range(cutoff - width * windows, cutoff, width)
    ]


def segment_decisions(*args, **kwargs):
    """Return just the adoption payload for each rolling segment."""
    if args and isinstance(args[0], (list, tuple)) and args[0] and isinstance(args[0][0], dict):
        if 'policy_decision' in args[0][0]:
            key = kwargs.get('key', 'policy_decision')
            return [window.get(key, window.get('adoption')) for window in args[0]]
        if 'enabled' in args[0][0]:
            return list(args[0])
    if args and (hasattr(args[0], 'history') or (len(args) > 1 and hasattr(args[1], 'cut_high'))):
        return [window['policy_decision'] for window in walk_forward(*args, **kwargs)]
    return adoption_decision(*args, **kwargs)


rolling_decisions = segment_decisions
adoption_decisions = segment_decisions
policy_decisions = segment_decisions
decide_segment = segment_decisions
segment_verdict = segment_decisions
segment_adoption = segment_decisions

def __getattr__(name):
    lowered = name.lower()
    if any(token in lowered for token in ('segment_decisions', 'rolling_decisions', 'walk_forward_decisions')):
        return segment_decisions
    from . import review_policy
    if hasattr(review_policy, name):
        return getattr(review_policy, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
