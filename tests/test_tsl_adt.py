import dataclasses

import pytest

from tsl import compile_source
from tsl.ast_nodes import (
    Action,
    Binary,
    Block,
    Dataset,
    Metric,
    Not,
    Number,
    Program,
    Rule,
    ast_depth,
)

COND = Metric('ns_green', 1)
KEEP = Action('keep')


def make_rule(name='a', priority=0, condition=COND, actions=(KEEP,), line=1):
    return Rule(name, priority, condition, actions, line)


@pytest.mark.parametrize('name, argument', [
    ('keep', None),
    ('change', None),
    ('defer', None),
    ('extend', 8),
    ('alert', 'text'),
])
def test_valid_actions_are_accepted(name, argument):
    assert Action(name, argument).name == name


@pytest.mark.parametrize('name, argument', [
    ('fly', None),
    ('keep', 3),
    ('extend', None),
    ('extend', '8'),
    ('extend', True),
    ('alert', 5),
    ('alert', None),
])
def test_invalid_actions_break_the_invariant(name, argument):
    with pytest.raises(AssertionError):
        Action(name, argument)


def test_rule_turns_a_list_of_actions_into_a_tuple():
    assert isinstance(make_rule(actions=[KEEP]).actions, tuple)


def test_rule_does_not_share_the_callers_list():
    actions = [KEEP]
    rule = make_rule(actions=actions)
    actions.append(Action('change'))
    assert rule.actions == (KEEP,)


@pytest.mark.parametrize('field, value', [
    ('name', ''),
    ('name', 5),
    ('priority', 1.5),
    ('priority', True),
    ('condition', 'ns_green'),
    ('actions', ()),
    ('actions', ('keep',)),
    ('line', -1),
])
def test_rule_rejects_values_that_break_the_invariant(field, value):
    with pytest.raises(AssertionError):
        make_rule(**{field: value})


def test_rule_fields_cannot_be_reassigned():
    rule = make_rule()
    with pytest.raises(dataclasses.FrozenInstanceError):
        rule.priority = 9


@pytest.mark.parametrize('node', [
    Number(1.0),
    Metric('ns_green', 1),
    Not(COND, 1),
    Binary('and', COND, COND, 1),
])
def test_expression_nodes_are_frozen(node):
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(node, 'extra', 1)


def test_empty_program_is_valid():
    assert Program()._check_rep()


def test_program_with_mixed_list_and_tuple_breaks_the_invariant():
    with pytest.raises(AssertionError):
        Program(blocks=[], datasets=(), rules=[])._check_rep()


def test_program_rejects_a_wrong_element_type():
    with pytest.raises(AssertionError):
        Program(rules=['not a rule'])._check_rep()


def test_freeze_returns_tuples_and_leaves_the_original_alone():
    program = Program(
        blocks=[Block('scenario', 's')],
        datasets=[Dataset('train', ['s'], 1)],
        rules=[make_rule()],
    )
    frozen = program.freeze()
    assert all(isinstance(c, tuple) for c in (frozen.blocks, frozen.datasets, frozen.rules))
    assert all(isinstance(c, list) for c in (program.blocks, program.datasets, program.rules))


def test_frozen_program_does_not_see_later_changes_to_the_builder():
    program = Program(rules=[make_rule('a')])
    frozen = program.freeze()
    program.rules.append(make_rule('b'))
    assert len(frozen.rules) == 1


def test_frozen_program_rejects_duplicate_rule_names():
    with pytest.raises(AssertionError, match='RI3'):
        Program(rules=[make_rule('a'), make_rule('a')]).freeze()


def test_frozen_program_rejects_a_rule_with_two_decisions():
    two = make_rule(actions=(Action('keep'), Action('change')))
    with pytest.raises(AssertionError, match='RI4'):
        Program(rules=[two]).freeze()


def test_frozen_program_accepts_an_alert_beside_one_decision():
    ok = make_rule(actions=(Action('change'), Action('alert', 'x')))
    assert Program(rules=[ok]).freeze().rules == (ok,)


def test_frozen_program_rejects_extend_of_zero():
    with pytest.raises(AssertionError, match='RI5'):
        Program(rules=[make_rule(actions=(Action('extend', 0),))]).freeze()


def test_compile_source_hands_out_the_frozen_rules():
    rules = compile_source('rule a: when ns_green then keep;')['rules']
    assert isinstance(rules, tuple) and isinstance(rules[0].actions, tuple)


@pytest.mark.parametrize('node, depth', [
    (Number(1.0), 0),
    (COND, 0),
    (Not(COND, 1), 1),
    (Binary('and', COND, COND, 1), 1),
    (Binary('and', Not(COND, 1), COND, 1), 2),
    (Binary('or', COND, Binary('and', COND, Not(COND, 1), 1), 1), 3),
])
def test_ast_depth_counts_operator_levels(node, depth):
    assert ast_depth(node) == depth
