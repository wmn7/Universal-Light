import json
import os

import pytest

from tsl import TSLError, compile_file, compile_source
from tsl.evaluator import decide

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'examples')
RULES = compile_file(os.path.join(HERE, 'rules.tsl'))['rules']
with open(os.path.join(HERE, 'cases.json')) as handle:
    CASES = json.load(handle)


@pytest.mark.parametrize('case', CASES, ids=[case['name'] for case in CASES])
def test_sample_cases(case):
    assert decide(RULES, case['input'])['winner'] == case['winner']


def test_every_rule_wins_at_least_once():
    """Each rule in rules.tsl must be the winner of some sample case."""
    winners = {case['winner'] for case in CASES}
    assert winners == {rule.name for rule in RULES}


def test_precedence_and_ties():
    rules = compile_source('rule a: when 1 + 2 * 3 == 7 then keep; rule b: when 1 < 2 then change;')['rules']
    assert decide(rules, CASES[0]['input'])['winner'] == 'a'


def test_no_match_defers():
    assert decide([], CASES[0]['input'])['actions'] == ['defer']


@pytest.mark.parametrize('source, message', [
    ('rule a: when avg_wiat > 1 then keep;', 'unknown metric'),
    ('rule a: when phase_time then keep;', 'true or false'),
    ('rule a: when ns_green > 1 then keep;', 'needs a number'),
    ('rule a: when ns_green then fly;', 'unknown action'),
    ('rule a: when ns_green then keep, change;', 'exactly one'),
    ('rule a: when ns_green then keep', "expected ';'"),
])
def test_bad_rules(source, message):
    with pytest.raises(TSLError, match=message):
        compile_source(source)


def test_missing_input():
    with pytest.raises(TSLError, match='missing'):
        decide(RULES, {})
