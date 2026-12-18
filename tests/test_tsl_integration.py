"""TSL meets Person 2's runtime types: records, events and the metrics store (Person 1)."""
import json
import os

import pytest

np = pytest.importorskip('numpy')
telemetry = pytest.importorskip('runtime.telemetry')
event_log = pytest.importorskip('runtime.event_log')
metrics_store = pytest.importorskip('runtime.metrics_store')

from tsl import compile_file, compile_source
from tsl.evaluator import decide
from tsl.semantics import METRICS
from tsl.sumo_agent import CHANGE, KEEP, choose, plain_metrics, to_event

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.join(HERE, '..', 'tsl', 'examples')
RULES = compile_file(os.path.join(EXAMPLES, 'rules.tsl'))['rules']
CASES = json.load(open(os.path.join(EXAMPLES, 'cases.json'), encoding='utf-8'))
VALUES = CASES[0]['input']


def test_metric_names_and_types_match_the_tsl_checker():
    assert telemetry.METRIC_TYPES == METRICS


def test_every_case_becomes_a_valid_record_and_a_valid_event():
    for step, case in enumerate(CASES):
        record = telemetry.TelemetryRecord(step, 'J1', case['input'])
        outcome = decide(RULES, record.metrics)
        event_log.Event(record.step, record.junction_id, outcome['winner'], outcome['actions'], 'rules')


def test_numpy_scalars_are_rejected_by_the_record_so_they_must_be_converted():
    with pytest.raises(ValueError, match='avg_wait'):
        telemetry.TelemetryRecord(1, 'J1', dict(VALUES, avg_wait=np.float32(2.5)))


def test_plain_metrics_turns_numpy_scalars_into_plain_python():
    numpy_values = dict(VALUES, avg_wait=np.float32(2.5), phase_time=np.int64(7), ns_green=np.bool_(True))
    record = telemetry.TelemetryRecord(1, 'J1', plain_metrics(numpy_values))
    assert record.metrics['avg_wait'] == 2.5 and record.metrics['phase_time'] == 7
    assert record.metrics['ns_green'] is True


def test_plain_metrics_does_not_hide_bad_values():
    with pytest.raises(ValueError, match='ns_green'):
        telemetry.TelemetryRecord(1, 'J1', plain_metrics(dict(VALUES, ns_green='yes')))
    with pytest.raises(ValueError, match='avg_wait'):
        telemetry.TelemetryRecord(1, 'J1', plain_metrics(dict(VALUES, avg_wait=np.float32('nan'))))


def test_plain_metrics_does_not_change_its_input():
    original = dict(VALUES, avg_wait=np.float32(2.5))
    plain_metrics(original)
    assert isinstance(original['avg_wait'], np.float32)


@pytest.mark.parametrize('decision', ['keep', 'change', 'defer', 'extend 10', 'change, alert "x"'])
@pytest.mark.parametrize('mode', ['rules', 'both', 'fixed', 'ai'])
def test_every_mode_and_decision_gives_a_valid_event(mode, decision):
    rules = compile_source(f'rule a: when ns_green then {decision};')['rules']
    values = dict(VALUES, ns_green=True)
    outcome = decide(rules, values) if mode in ('rules', 'both') else None
    action, source = choose(mode, rules, values if mode in ('rules', 'both') else None, lambda: KEEP)
    event = to_event(1, 'J1', outcome, action, source)
    assert event.source == source and source in event_log.SOURCES


def test_event_records_the_action_the_model_took_and_the_rule_that_deferred():
    rules = compile_source('rule a: when ns_green then defer;')['rules']
    outcome = decide(rules, dict(VALUES, ns_green=True))
    action, source = choose('both', rules, dict(VALUES, ns_green=True), lambda: CHANGE)
    event = to_event(1, 'J1', outcome, action, source)
    assert (event.source, event.winner, event.actions) == ('model', 'a', ('change',))


def test_event_for_the_ai_only_mode_has_no_winner():
    event = to_event(1, 'J1', None, KEEP, 'model')
    assert (event.source, event.winner, event.actions) == ('model', None, ('keep',))


def test_event_for_the_fixed_baseline_is_a_change_with_no_winner():
    event = to_event(1, 'J1', None, CHANGE, 'fixed')
    assert (event.source, event.winner, event.actions) == ('fixed', None, ('change',))


def test_store_counts_every_mode_by_source():
    store = metrics_store.MetricsStore()
    rules = compile_source('rule a: when ns_green then defer;')['rules']
    values = dict(VALUES, ns_green=True)
    for step, mode in enumerate(('rules', 'both', 'fixed', 'ai')):
        outcome = decide(rules, values) if mode in ('rules', 'both') else None
        action, source = choose(mode, rules, values if mode in ('rules', 'both') else None, lambda: KEEP)
        store.record_telemetry()
        store.record_decision(to_event(step, 'J1', outcome, action, source))
    counters = store.snapshot().counters
    assert counters['records'] == counters['decisions'] == 4
    assert (counters['by_rules'], counters['by_model'], counters['by_fixed']) == (1, 2, 1)
    assert counters['defer'] == 1 and counters['change'] == 1 and counters['keep'] == 2


@pytest.mark.parametrize('actions', ['defer', 'defer, alert "x"', 'alert "x", defer', 'keep', 'change', 'extend 5'])
def test_a_worker_and_choose_agree_on_who_decides(actions):
    workers = pytest.importorskip('runtime.workers')
    rules = compile_source(f'rule a: when ns_green then {actions};')['rules']
    _, expected_source = choose('both', rules, dict(VALUES, ns_green=True), lambda: KEEP)
    store = metrics_store.MetricsStore()
    worker = workers.IntersectionWorker(
        'J1', iter([telemetry.TelemetryRecord(0, 'J1', dict(VALUES, ns_green=True))]),
        rules, store, fallback=lambda record: 'keep')
    worker.start()
    worker.join(10)
    assert worker.error is None
    assert store.snapshot().events[0].source == expected_source
