import pytest

from tsl import TSLError, compile_source
from tsl.lexer import tokenize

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


def winner(source, values=VALUES):
    from tsl.evaluator import decide
    return decide(compile_source(source)['rules'], values)['winner']


def test_b1_subtraction_without_spaces_between_metrics():
    assert winner('rule a: when ns_occupancy-ew_occupancy > 0.25 then change;') == 'a'


def test_b1_subtraction_metric_minus_number_without_spaces():
    assert winner('rule a: when phase_time-5 == 15 then change;') == 'a'


def test_b1_connection_label_keeps_its_hyphen():
    tokens = [t.text for t in tokenize('connection WE-EW: "E0 E1"')]
    assert tokens[:4] == ['connection', 'WE', '-', 'EW']


def _rule(condition):
    return f'rule a: when {condition} then keep;'


SHAPES = [
    ('parentheses', lambda n: '(' * n + 'ns_green' + ')' * n, 100, 101),
    ('not-chain', lambda n: 'not ' * n + 'ns_green', 100, 101),
    ('and-chain', lambda n: ' and '.join(['ns_green'] * n), 101, 102),
]


@pytest.mark.parametrize('name, build, at_limit, over', SHAPES, ids=[s[0] for s in SHAPES])
def test_depth_at_limit_is_accepted(name, build, at_limit, over):
    assert winner(_rule(build(at_limit))) == 'a'


@pytest.mark.parametrize('name, build, at_limit, over', SHAPES, ids=[s[0] for s in SHAPES])
@pytest.mark.parametrize('huge', [False, True], ids=['just-over', 'huge'])
def test_depth_over_limit_is_a_tsl_error_not_a_crash(name, build, at_limit, over, huge):
    with pytest.raises(TSLError, match='nested'):
        compile_source(_rule(build(5000 if huge else over)))


def test_compile_source_returns_rules_as_tuple():
    rules = compile_source('rule a: when ns_green then keep;')['rules']
    assert isinstance(rules, tuple)


def test_rule_cannot_be_changed_after_compile():
    rule = compile_source('rule a: when ns_green then keep;')['rules'][0]
    with pytest.raises(Exception):
        rule.priority = 9
    assert isinstance(rule.actions, tuple)
