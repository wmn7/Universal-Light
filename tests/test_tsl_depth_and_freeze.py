"""Depth guard on the evaluator and type checker (B6) and frozen Program immutability (Person 1)."""
import pytest

from tsl import TSLError
from tsl.ast_nodes import MAX_DEPTH, Action, Metric, Not, Program, Rule
from tsl.evaluator import decide, evaluate
from tsl.semantics import type_of

VALUES = dict(
    phase_time=1,
    avg_wait=1,
    green_occupancy=0.1,
    red_occupancy=0.1,
    ns_occupancy=0.1,
    ew_occupancy=0.1,
    ns_green=True,
    emergency_on_green=False,
    emergency_on_red=False,
)


def nots(levels):
    node = Metric('ns_green', 1)
    for _ in range(levels):
        node = Not(node, 1)
    return node


def test_b6_evaluate_on_a_huge_tree_is_a_tsl_error_not_a_recursion_error():
    with pytest.raises(TSLError, match='nested'):
        evaluate(nots(5000), VALUES)


def test_b6_decide_on_a_huge_condition_is_a_tsl_error():
    rule = Rule('deep', 0, nots(5000), [Action('keep')], 1)
    with pytest.raises(TSLError, match='nested'):
        decide([rule], VALUES)


def test_b6_type_of_on_a_huge_tree_is_a_tsl_error():
    with pytest.raises(TSLError, match='nested'):
        type_of(nots(5000))


def test_evaluate_accepts_exactly_the_limit():
    assert evaluate(nots(MAX_DEPTH), VALUES) is True


def test_evaluate_rejects_one_over_the_limit():
    with pytest.raises(TSLError):
        evaluate(nots(MAX_DEPTH + 1), VALUES)


def test_a_frozen_program_cannot_be_reassigned():
    frozen = Program(rules=[Rule('a', 0, Metric('ns_green', 1), [Action('keep')], 1)]).freeze()
    for field in ('rules', 'blocks', 'datasets'):
        with pytest.raises(AttributeError):
            setattr(frozen, field, ())


def test_a_builder_can_still_be_filled_in():
    program = Program()
    program.rules.append(Rule('a', 0, Metric('ns_green', 1), [Action('keep')], 1))
    program.rules = list(program.rules)
    assert len(program.rules) == 1
