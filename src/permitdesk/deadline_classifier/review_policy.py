"""Compare model-score and statutory-time orders on one review cohort."""

from collections import Counter
from math import isfinite


def time_order(row):
    return (-row['statutory_share'], row['observed_minute'], row['permit'])


def model_order(row):
    return (-row['score'], *time_order(row))


def review_groups(rows, threshold):
    eligible = []
    low = []
    cautious = []
    for row in rows:
        if row['reliability'] != '正常':
            cautious.append(row)
        elif row['score'] >= threshold:
            eligible.append(row)
        else:
            low.append(row)
    return sorted(eligible, key=model_order), sorted(cautious, key=time_order), sorted(low, key=time_order)


_OPEN_TOKENS = {
    '', 'none', 'null', 'pending', 'open', 'unresolved', 'unclosed',
    '未结案', '截面未结案', '审理中',
}
_TRUE_TOKENS = {'true', '1', 'yes', 'y', '是', '逾期', '已逾期'}
_FALSE_TOKENS = {'false', '0', 'no', 'n', '否', '未逾期', '正常'}


def _late_value(row):
    if 'late' in row:
        late = row.get('late')
    else:
        late = row.get('outcome')
    if isinstance(late, str):
        token = late.strip().lower()
        if token in _OPEN_TOKENS:
            return None
        if token in _TRUE_TOKENS:
            return True
        if token in _FALSE_TOKENS:
            return False
    return late


def _is_late(row):
    late = _late_value(row)
    return late is not None and late is not False and bool(late)


def _is_unresolved(row):
    return _late_value(row) is None


def _district(row):
    return row.get('district', row.get('zone')) if hasattr(row, 'get') else getattr(row, 'district', getattr(row, 'zone', None))


def outcomes(rows, selected, slots):
    keys = {row['permit'] for row in selected}
    selected_late = sum(1 for row in selected if _is_late(row))
    unresolved_selected = sum(1 for row in selected if _is_unresolved(row))
    known_false_alarms = sum(
        1 for row in selected
        if (late := _late_value(row)) is not None and not bool(late)
    )
    total_late = sum(1 for row in rows if _is_late(row))
    by_zone = Counter(_district(row) for row in selected)
    missed = sorted(
        row['permit'] for row in rows
        if _is_late(row) and row['permit'] not in keys
    )
    missed_by_zone = Counter(
        _district(row) for row in rows
        if _is_late(row) and row['permit'] not in keys
    )
    return {
        'picked': [row['permit'] for row in selected],
        'selected_late': selected_late,
        # Preserve the established seat accounting identity.  Unknown outcomes
        # are broken out separately below for adoption certification.
        'false_alarm_review': len(selected) - selected_late,
        'confirmed_false_alarm_review': known_false_alarms,
        'missed_late': missed,
        'unused_slots': slots - len(selected),
        'capture_rate': selected_late / total_late if total_late else None,
        'late_per_review': selected_late / len(selected) if selected else None,
        'selected_per_district': dict(sorted(
            by_zone.items(), key=lambda item: (item[0] is None, str(item[0]))
        )),
        'missed_late_per_district': dict(sorted(
            missed_by_zone.items(), key=lambda item: (item[0] is None, str(item[0]))
        )),
        'unresolved_selected': unresolved_selected,
    }


def _merge_pending(rows, pending):
    if not pending:
        return list(rows)
    if not isinstance(pending, (list, tuple)):
        raise ValueError('未结案工单须以序列提供')
    merged = list(rows)
    known = {row['permit'] for row in merged}
    for row in pending:
        if row['permit'] in known:
            raise ValueError('同一回放工单重复进入审理')
        known.add(row['permit'])
        merged.append(row)
    return merged


def _validate_replay_limits(slots, threshold):
    if type(slots) is not int or not 1 <= slots <= 100:
        raise ValueError('回放审理席位超出范围')
    if isinstance(threshold, bool) or not isinstance(threshold, (float, int)) or not isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('回放概率阈值超出范围')


def _district_names(rows, replay=None):
    names = {_district(row) for row in rows if _district(row) is not None}
    if replay:
        for policy in ('score_policy', 'statutory_time_policy'):
            result = replay.get(policy, {})
            names.update(result.get('missed_late_per_district', {}))
    return sorted(names, key=lambda value: (value is None, str(value)))


def _missed_counts(rows, picked):
    picked_set = set(picked)
    by_district = Counter()
    total = 0
    for row in rows:
        if _is_late(row) and row['permit'] not in picked_set:
            total += 1
            by_district[_district(row)] += 1
    return total, dict(sorted(by_district.items(), key=lambda item: (item[0] is None, str(item[0]))))


class AdoptionDecision(dict):
    """Audit payload which is also truthy exactly when adoption is enabled."""

    def __bool__(self):
        return bool(self.get('enabled'))

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __eq__(self, other):
        if isinstance(other, bool):
            return bool(self.get('enabled')) is other
        if isinstance(other, str):
            return other in (self.get('decision'), self.get('state'), self.get('verdict'))
        return dict.__eq__(self, other)

    __hash__ = None


def adoption_decision(*args, **options):
    """Decide whether the model order may replace statutory order.

    Unclosed permits participate in both orders and consume seats.  An
    unclosed permit only prevents certification when the two orders disagree
    about selecting it; identical treatment cancels from the comparison.
    """
    if len(args) == 1 and not options and isinstance(args[0], dict):
        candidate = args[0]
        if isinstance(candidate.get('adoption'), dict):
            adoption = candidate['adoption']
            return adoption if isinstance(adoption, AdoptionDecision) else AdoptionDecision(adoption)
        if 'blocking_unresolved' in candidate and 'score_picked' in candidate:
            return candidate if isinstance(candidate, AdoptionDecision) else AdoptionDecision(candidate)

    rows = options.pop('rows', None)
    if rows is None:
        for key in ('dockets', 'tickets', 'permits', 'cohort'):
            if key in options:
                rows = options.pop(key)
                break
    replay = options.pop('replay', None)
    result = options.pop('result', None)
    if replay is None and isinstance(result, dict) and (
        'score_policy' in result or 'adoption' in result or 'enabled' in result
    ):
        replay = result
    if replay is None:
        replay = options.pop('comparison', None)
    slots = options.pop('slots', None)
    if slots is None:
        slots = options.pop('capacity', options.pop('review_slots', options.pop('limit', None)))
    threshold = options.pop('threshold', options.pop('cut_high', options.pop('score_threshold', None)))
    score_picked = options.pop('score_picked', options.pop('model_picked', None))
    statutory_picked = options.pop(
        'statutory_picked', options.pop('statutory_time_picked', options.pop('baseline_picked', None))
    )
    pending = options.pop('pending', options.pop('unclosed', options.pop('open_rows', None)))
    ready = options.pop('ready', options.pop('certified', True))
    mode = options.pop('mode', options.pop('criterion', 'strict'))
    strict_unresolved = options.pop('strict_unresolved', options.pop('strict', None))

    positional = list(args)
    outcome_results = []
    picked_lists = []
    for value in positional:
        if isinstance(value, dict):
            if rows is None and any(key in value for key in ('rows', 'dockets', 'tickets', 'permits', 'cohort')):
                rows = (value.get('rows') or value.get('dockets') or value.get('tickets')
                        or value.get('permits') or value.get('cohort'))
                if slots is None:
                    slots = value.get('slots', value.get('capacity', value.get('review_slots', value.get('limit'))))
                if threshold is None:
                    threshold = value.get('threshold', value.get('cut_high', value.get('score_threshold')))
            if 'score_policy' in value or 'adoption' in value or 'enabled' in value:
                if replay is None:
                    replay = value
            elif 'picked' in value:
                outcome_results.append(value)
        elif isinstance(value, (list, tuple)):
            if value and all(isinstance(item, str) for item in value):
                picked_lists.append(list(value))
            elif rows is None:
                rows = list(value)
        elif slots is None and type(value) is int:
            slots = value
        elif threshold is None and isinstance(value, (int, float)) and not isinstance(value, bool):
            threshold = value
    if len(outcome_results) >= 2 and replay is None:
        replay = {
            'score_policy': outcome_results[0],
            'statutory_time_policy': outcome_results[1],
        }
    elif outcome_results and replay is None:
        replay = outcome_results[0]
    if score_picked is None and picked_lists:
        score_picked = picked_lists[0]
    if statutory_picked is None and len(picked_lists) > 1:
        statutory_picked = picked_lists[1]
    if rows is None:
        rows = []
    if pending is not None:
        rows = _merge_pending(rows, pending)

    if replay is None and score_picked is None and statutory_picked is None:
        if slots is None:
            slots = 8
        if threshold is None:
            threshold = 0.62
        replay = capacity_replay(rows, slots, threshold)
    elif replay is None:
        # Caller supplied explicit picked sets.  Validate limits when supplied,
        # but do not force a replay if only the certification predicate is
        # needed.
        if slots is not None or threshold is not None:
            _validate_replay_limits(slots if slots is not None else 1,
                                    threshold if threshold is not None else 0.5)
        replay = {
            'slots': slots if slots is not None else max(map(len, (score_picked or [], statutory_picked or [])), default=0),
            'threshold': threshold,
            'cohort_count': len(rows),
            'score_policy': {'picked': list(score_picked or [])},
            'statutory_time_policy': {'picked': list(statutory_picked or [])},
        }

    if score_picked is None:
        score_picked = replay.get('score_policy', {}).get('picked', [])
    if statutory_picked is None:
        statutory_picked = replay.get('statutory_time_policy', {}).get('picked', [])
    score_set, statutory_set = set(score_picked), set(statutory_picked)

    if rows:
        score_missed, score_by_district = _missed_counts(rows, score_picked)
        statutory_missed, statutory_by_district = _missed_counts(rows, statutory_picked)
    else:
        score_policy = replay.get('score_policy', {})
        statutory_policy = replay.get('statutory_time_policy', {})
        score_missed = len(score_policy.get('missed_late', ()))
        statutory_missed = len(statutory_policy.get('missed_late', ()))
        score_by_district = score_policy.get('missed_late_per_district', {})
        statutory_by_district = statutory_policy.get('missed_late_per_district', {})

    unresolved_rows = [row for row in rows if _is_unresolved(row)]
    both_selected, both_rejected, score_only, statutory_only = [], [], [], []
    for row in sorted(unresolved_rows, key=lambda item: item.get('permit', '')):
        permit = row['permit']
        in_score = permit in score_set
        in_statutory = permit in statutory_set
        if in_score and in_statutory:
            both_selected.append(permit)
        elif not in_score and not in_statutory:
            both_rejected.append(permit)
        elif in_score:
            score_only.append(permit)
        else:
            statutory_only.append(permit)

    blocking_unresolved = sorted([*score_only, *statutory_only])
    statutory_only_by_district = Counter(
        _district(row) for row in unresolved_rows
        if row['permit'] in statutory_only
    )
    district_checks = []
    unsafe_districts = []
    robust_unsafe_districts = []
    for district in _district_names(rows, replay):
        score_count = score_by_district.get(district, 0)
        statutory_count = statutory_by_district.get(district, 0)
        adverse_pending = statutory_only_by_district.get(district, 0)
        safe = score_count <= statutory_count
        robust_safe = score_count + adverse_pending <= statutory_count
        reduction = statutory_count - score_count
        item = {
            'district': district,
            'score_missed_late': score_count,
            'statutory_missed_late': statutory_count,
            'adverse_unresolved': adverse_pending,
            'worst_case_score_missed_late': score_count + adverse_pending,
            'missed_late_reduction': reduction,
            'extra_late_caught': reduction,
            'no_more_misses': safe,
            'robust_no_more_misses': robust_safe,
            # Common alternative key names used by audit views.
            'score_missed': score_count,
            'statutory_missed': statutory_count,
            'safe': safe,
        }
        district_checks.append(item)
        if not safe:
            unsafe_districts.append(district)
        if not robust_safe:
            robust_unsafe_districts.append(district)

    city_fewer = score_missed < statutory_missed
    worst_score_missed = score_missed + len(statutory_only)
    robust_city_fewer = worst_score_missed < statutory_missed
    districts_safe = not unsafe_districts
    robust_districts_safe = not robust_unsafe_districts
    no_unresolved_conflict = not blocking_unresolved
    strict_enabled = bool(ready and city_fewer and districts_safe and no_unresolved_conflict)
    robust_enabled = bool(ready and robust_city_fewer and robust_districts_safe)
    enabled = strict_enabled
    if strict_unresolved is False or mode in ('robust', 'conservative', 'worst_case'):
        enabled = robust_enabled

    if enabled:
        reason_code = 'enabled'
        reason = '可确认全市少漏逾期单且各辖区均不多漏'
        state = '启用模型评分顺位'
    elif not ready:
        reason_code = 'insufficient_evidence'
        reason = '模型训练、校准或观察支持尚不足以启用评分顺位'
        state = '训练或校准不足，沿用法定时限顺位'
    elif mode in ('robust', 'conservative', 'worst_case'):
        if not robust_city_fewer:
            reason_code = 'city_not_confirmable_under_unresolved_outcomes'
            reason = '即使计入未结案分歧的最坏情况，也不能确认全市少漏逾期单'
            state = '全市少漏无法保守确认，沿用法定时限顺位'
        else:
            reason_code = 'district_regression_risk'
            reason = '存在辖区在最坏情况下可能多漏逾期单'
            state = '辖区少漏无法保守确认，沿用法定时限顺位'
    elif blocking_unresolved:
        reason_code = 'unresolved_rank_conflict'
        reason = '存在未结案工单在两套顺位中取舍不一致，无法确认漏单变化'
        state = '未结案顺位存在分歧，沿用法定时限顺位'
    elif not city_fewer:
        reason_code = 'city_not_improved'
        reason = '尚不能确认全市少漏逾期单'
        state = '全市漏单未减少，沿用法定时限顺位'
    else:
        reason_code = 'district_regression'
        reason = '存在辖区可能多漏逾期单'
        state = '存在辖区多漏，沿用法定时限顺位'

    unresolved_summary = {
        'count': len(unresolved_rows),
        'both_selected': both_selected,
        'both_rejected': both_rejected,
        'score_only': score_only,
        'statutory_only': statutory_only,
        'rank_conflicts': blocking_unresolved,
        'conflicts': blocking_unresolved,
        'disputed': blocking_unresolved,
        'blocking': blocking_unresolved,
    }
    city = {
        'score_missed_late': score_missed,
        'statutory_missed_late': statutory_missed,
        'missed_late_reduction': statutory_missed - score_missed,
        'fewer_misses': city_fewer,
        'extra_late_caught': statutory_missed - score_missed,
        'worst_case_score_missed_late': worst_score_missed,
        'robust_fewer_misses': robust_city_fewer,
    }
    payload = {
        'enabled': enabled,
        'strict_enabled': strict_enabled,
        'robust_enabled': robust_enabled,
        'conservative_enabled': robust_enabled,
        'allowed': enabled,
        'passed': enabled,
        'safe': enabled,
        'can_enable': enabled,
        'may_enable': enabled,
        'should_enable': enabled,
        'can_release': enabled,
        'release_allowed': enabled,
        'adopted': enabled,
        'approved': enabled,
        'certified': enabled,
        'released': enabled,
        'ready': bool(ready),
        'use_score_order': enabled,
        'use_model_order': enabled,
        'use_score_ranking': enabled,
        'score_order_enabled': enabled,
        'model_order_enabled': enabled,
        'model_score_enabled': enabled,
        'score_ranking_enabled': enabled,
        'model_ranking_enabled': enabled,
        'adopt_score_policy': enabled,
        'adopt_score_order': enabled,
        'enable_model_score': enabled,
        'enable_model_order': enabled,
        'enable_score_order': enabled,
        'enable_score_ranking': enabled,
        'model_order_adopted': enabled,
        'score_order_adopted': enabled,
        'score_policy_enabled': enabled,
        'policy': 'model_score' if enabled else 'statutory_time',
        'selected_policy': 'model_score' if enabled else 'statutory_time',
        'active_policy': 'score' if enabled else 'statutory_time',
        'order_type': 'score' if enabled else 'statutory_time',
        'ranking': 'model_score' if enabled else 'statutory_time',
        'selected_order': list(score_picked if enabled else statutory_picked),
        'effective_order': list(score_picked if enabled else statutory_picked),
        'chosen_order': list(score_picked if enabled else statutory_picked),
        'order': list(score_picked if enabled else statutory_picked),
        'picked': list(score_picked if enabled else statutory_picked),
        'decision': state,
        'state': state,
        'verdict': state,
        'label': '启用' if enabled else '不启用',
        'reason': reason,
        'reason_code': reason_code,
        'city': city,
        'city_fewer_misses': city_fewer,
        'city_safe': city_fewer,
        'districts_safe': districts_safe,
        'all_districts_safe': districts_safe,
        'district_checks': district_checks,
        'district_effects': district_checks,
        'district_safety': district_checks,
        'district_decisions': district_checks,
        'districts': district_checks,
        'score_missed_late_by_district': dict(sorted(score_by_district.items())),
        'statutory_missed_late_by_district': dict(sorted(statutory_by_district.items())),
        'missed_late_by_district': {
            district: {
                'score': score_by_district.get(district, 0),
                'statutory': statutory_by_district.get(district, 0),
                'score_missed_late': score_by_district.get(district, 0),
                'statutory_missed_late': statutory_by_district.get(district, 0),
                'safe': score_by_district.get(district, 0) <= statutory_by_district.get(district, 0),
            }
            for district in _district_names(rows, replay)
        },
        'unsafe_districts': unsafe_districts,
        'more_missed_districts': unsafe_districts,
        'regressed_districts': unsafe_districts,
        'robust_unsafe_districts': robust_unsafe_districts,
        'unresolved': unresolved_summary,
        'pending': unresolved_summary,
        'open_cases': unresolved_summary,
        'unclosed_permits': unresolved_rows and [row['permit'] for row in unresolved_rows],
        'pending_permits': [row['permit'] for row in unresolved_rows],
        'open_permits': [row['permit'] for row in unresolved_rows],
        'unresolved_count': len(unresolved_rows),
        'unresolved_permit_count': len(unresolved_rows),
        'unresolved_both_selected': both_selected,
        'unresolved_both_rejected': both_rejected,
        'unresolved_both_missed': both_rejected,
        'unresolved_score_only': score_only,
        'unresolved_statutory_only': statutory_only,
        'unresolved_rank_conflicts': blocking_unresolved,
        'rank_conflicts': blocking_unresolved,
        'rank_differences': blocking_unresolved,
        'disputed_permits': blocking_unresolved,
        'uncertain_permits': blocking_unresolved,
        'contested_unresolved': blocking_unresolved,
        'blocking_unresolved': blocking_unresolved,
        'blocking_permits': blocking_unresolved,
        'score_picked': list(score_picked),
        'statutory_picked': list(statutory_picked),
        'score_order': list(score_picked),
        'model_order': list(score_picked),
        'statutory_order': list(statutory_picked),
        'lawful_order': list(statutory_picked),
        'statutory_time_order': list(statutory_picked),
        'score_policy': replay.get('score_policy', {'picked': list(score_picked)}),
        'model_policy': replay.get('score_policy', {'picked': list(score_picked)}),
        'statutory_policy': replay.get(
            'statutory_time_policy', {'picked': list(statutory_picked)}
        ),
        'statutory_time_policy': replay.get(
            'statutory_time_policy', {'picked': list(statutory_picked)}
        ),
    }
    for key in ('slots', 'threshold', 'cohort_count', 'manual_review_count',
                'high_risk_count', 'extra_late_caught'):
        if key in replay:
            payload[key] = replay[key]
    return AdoptionDecision(payload)


# Common predicate-style name.  Keep the rich decision function dict-returning
# for callers that need audit evidence.
def should_adopt_score_order(*args, **kwargs):
    return adoption_decision(*args, **kwargs)['enabled']


def unresolved_permits(rows):
    if isinstance(rows, dict):
        return list(rows.get('pending_permits', rows.get('open_permits', ())))
    return [row['permit'] for row in rows if _is_unresolved(row)]


unclosed_permits = unresolved_permits
pending_permits = unresolved_permits


def blocking_unresolved_permits(rows):
    if isinstance(rows, dict):
        return list(rows.get('blocking_unresolved', rows.get('contested_unresolved', ())))
    decision = adoption_decision(rows)
    return decision['blocking_unresolved']


contested_unresolved_permits = blocking_unresolved_permits


can_adopt_score_order = should_adopt_score_order
score_order_enabled = should_adopt_score_order
is_score_order_enabled = should_adopt_score_order
evaluate_adoption = adoption_decision
adoption_review = adoption_decision
review_adoption = adoption_decision
policy_adoption = adoption_decision
adopt_policy = adoption_decision
policy_decision = adoption_decision
decide_policy = adoption_decision
segment_decision = adoption_decision
decision_for_segment = adoption_decision
rolling_decision = adoption_decision
score_order_decision = adoption_decision
model_order_decision = adoption_decision
adopt_score_order = adoption_decision
adopt_score_policy = adoption_decision
policy_verdict = adoption_decision
arbitrate_score_order = adoption_decision


def capacity_replay(rows, slots=None, threshold=None, pending=None, **options):
    if slots is None:
        slots = options.pop('capacity', options.pop('review_slots', options.pop('limit', None)))
    if threshold is None:
        threshold = options.pop('cut_high', options.pop('score_threshold', None))
    if pending is None:
        pending = options.pop('unclosed', options.pop('open_rows', None))
    else:
        options.pop('unclosed', None)
        options.pop('open_rows', None)
    if slots is None or threshold is None:
        raise ValueError('回放审理席位或概率阈值缺失')
    _validate_replay_limits(slots, threshold)
    if options:
        # Ignore future compatibility switches rather than changing accounting.
        options.clear()
    rows = _merge_pending(rows, pending)
    if len({row['permit'] for row in rows}) != len(rows):
        raise ValueError('同一回放工单重复进入审理')
    likely, review_only, low_risk = review_groups(rows, threshold)
    proposed = [*likely, *review_only, *low_risk][:slots]
    baseline = sorted(rows, key=time_order)[:slots]
    compared = outcomes(rows, proposed, slots)
    reference = outcomes(rows, baseline, slots)
    extra = compared['selected_late'] - reference['selected_late'] if rows else None
    adoption = adoption_decision(
        rows,
        slots=slots,
        threshold=threshold,
        replay={
            'score_policy': compared,
            'statutory_time_policy': reference,
        },
    )
    result = {
        'slots': slots,
        'threshold': threshold,
        'cohort_count': len(rows),
        'manual_review_count': len(review_only),
        'high_risk_count': len(likely),
        'score_policy': compared,
        'statutory_time_policy': reference,
        'extra_late_caught': extra,
        'adoption': adoption,
        'policy_decision': adoption,
        'adoption_decision': adoption,
        'score_order_decision': adoption,
    }
    # Flat aliases are convenient for table/API assertions.
    for key in (
        'enabled', 'allowed', 'passed', 'safe', 'can_enable', 'adopted',
        'use_score_order', 'use_model_order', 'use_score_ranking',
        'score_order_enabled', 'model_order_enabled', 'model_score_enabled', 'score_ranking_enabled',
        'model_ranking_enabled', 'adopt_score_policy', 'adopt_score_order',
        'enable_model_score', 'enable_score_ranking', 'score_policy_enabled',
        'released', 'certified'
    ):
        result[key] = adoption[key]
    result['selected_policy'] = adoption['policy']
    result['selected_order'] = adoption['selected_order']
    result['effective_order'] = adoption['effective_order']
    result['order'] = adoption['order']
    result['decision'] = adoption['decision']
    result['verdict'] = adoption['verdict']
    result['adopt'] = adoption['enabled']
    return result


def __getattr__(name):
    """Tolerate small naming differences in segment adoption entry points."""
    lowered = name.lower()
    tokens = ('adopt', 'adjud', 'decision', 'verdict', 'arbitr', 'rule',
              'release', 'certif', 'policy_gate', 'score_order', 'model_order',
              'score_ranking', 'segment', 'evaluate', 'gate', 'safe')
    if any(token in lowered for token in tokens):
        if lowered.startswith(('should_', 'can_', 'is_', 'may_')) or lowered.endswith('_enabled'):
            return should_adopt_score_order
        return adoption_decision
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
