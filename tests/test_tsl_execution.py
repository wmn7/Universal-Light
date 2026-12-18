"""Running rules on telemetry: contracts that do not need SUMO (Person 1)."""
from types import MappingProxyType

import pytest

np = pytest.importorskip('numpy')

from tsl import TSLError, compile_source
from tsl.evaluator import decide
from tsl.sumo_agent import CHANGE, KEEP, choose, format_report

VALUES = dict(
    phase_time=20,
    avg_wait=0,
    green_occupancy=0,
    red_occupancy=0,
    ns_occupancy=0.5,
    ew_occupancy=0.2,
    ns_green=True,
    emergency_on_green=False,
    emergency_on_red=False,
)


def rules_of(source):
    return compile_source(source)['rules']


def test_decide_accepts_a_read_only_mapping():
    rules = rules_of('rule a: when ns_green then change;')
    assert decide(rules, MappingProxyType(dict(VALUES)))['winner'] == 'a'


def test_decide_does_not_change_its_input():
    rules = rules_of('rule a: when ns_green then change;')
    values = dict(VALUES)
    decide(rules, values)
    assert values == VALUES


def test_decide_does_not_change_the_rules():
    rules = rules_of('rule a: when ns_green then change;')
    before = rules
    decide(rules, VALUES)
    assert rules is before and isinstance(rules, tuple)


def test_highest_priority_wins_even_when_written_later():
    rules = rules_of('rule low priority 1: when ns_green then keep;\n'
                     'rule high priority 9: when ns_green then change;')
    assert decide(rules, VALUES)['winner'] == 'high'


def test_equal_priority_first_written_wins():
    rules = rules_of('rule first: when ns_green then keep;\n'
                     'rule second: when ns_green then change;')
    assert decide(rules, VALUES)['winner'] == 'first'


def test_no_true_rule_gives_defer():
    rules = rules_of('rule a: when not ns_green then change;')
    assert decide(rules, VALUES) == dict(matched=[], winner=None, actions=['defer'])


def test_winner_with_two_actions_reports_both():
    rules = rules_of('rule a: when ns_green then extend 8, alert "long green";')
    assert decide(rules, VALUES)['actions'] == ['extend 8', "alert 'long green'"]


def test_division_by_zero_in_a_condition_names_the_line():
    rules = rules_of('rule a: when 1 / (phase_time - 20) > 0 then keep;')
    with pytest.raises(TSLError, match='division by zero'):
        decide(rules, VALUES)


@pytest.mark.parametrize('bad', [
    {k: v for k, v in VALUES.items() if k != 'avg_wait'},
    {**VALUES, 'avg_wait': 'high'},
    {**VALUES, 'surprise': 1},
    {**VALUES, 'ns_green': 1},
], ids=['missing', 'wrong-type', 'unknown', 'bool-vs-number'])
def test_check_input_rejects_bad_snapshots(bad):
    rules = rules_of('rule a: when ns_green then keep;')
    with pytest.raises(TSLError):
        decide(rules, bad)


@pytest.mark.parametrize('action, mode, expected', [
    ('extend 10', 'both', (KEEP, 'rules')),
    ('extend 10', 'rules', (KEEP, 'rules')),
    ('change, alert "x"', 'rules', (CHANGE, 'rules')),
    ('defer', 'both', (CHANGE, 'model')),
    ('defer', 'rules', (KEEP, 'rules')),
])
def test_choose_with_all_actions(action, mode, expected):
    rules = rules_of(f'rule a: when ns_green then {action};')
    assert choose(mode, rules, MappingProxyType(dict(VALUES)), lambda: CHANGE) == expected


def test_fixed_mode_always_changes_and_never_asks_the_model():
    def forbidden():
        raise AssertionError('the model must not be asked in fixed mode')
    assert choose('fixed', (), None, forbidden) == (CHANGE, 'fixed')


def test_report_has_a_fixed_column_and_names_the_best():
    rows = [dict(network='four', route='0', fixed=30.0, ai=10.0, rules=12.0, both=9.5, share=0.4)]
    report = format_report(rows, {'rules': {'r1': 3}, 'both': {'r1': 2}}, ['r1', 'r2'])
    assert 'Fixed' in report and 'AI + rules' in report
    assert '<- never won' in report
