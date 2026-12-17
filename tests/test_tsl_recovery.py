"""Syntax error recovery and multi-error reporting (Person 1)."""
import pytest

from tsl import TSLError, TSLErrors, compile_source
from tsl.ast_builder import build_ast

TWO_SYNTAX_MISTAKES = '''rule ok: when ns_green then keep;
rule a: when then keep;
rule good: when ns_green then change;

rule b when ns_green then keep;
rule fine: when ns_green then defer;
'''


def lines(error):
    return [e.line for e in error.errors]


def test_two_syntax_mistakes_are_both_reported_with_their_lines():
    with pytest.raises(TSLErrors) as caught:
        compile_source(TWO_SYNTAX_MISTAKES)
    assert lines(caught.value) == [2, 5]


def test_errors_are_sorted_by_line():
    with pytest.raises(TSLErrors) as caught:
        compile_source(TWO_SYNTAX_MISTAKES)
    assert lines(caught.value) == sorted(lines(caught.value))


def test_tsl_errors_is_caught_by_existing_except_tsl_error():
    with pytest.raises(TSLError):
        compile_source(TWO_SYNTAX_MISTAKES)


def test_empty_source_gives_no_rules():
    assert compile_source('')['rules'] == ()


def test_stray_character_is_an_error_not_a_traceback():
    with pytest.raises(TSLErrors) as caught:
        compile_source('rule a: when ns_green then keep; @')
    assert lines(caught.value) == [1]


def test_source_ending_in_the_middle_of_a_rule_terminates():
    with pytest.raises(TSLErrors):
        compile_source('rule a: when ns_green and')


def test_only_garbage_terminates():
    with pytest.raises(TSLErrors):
        compile_source(')))) ((((')


def test_error_inside_a_scenario_block_does_not_hide_a_later_rule_error():
    source = 'scenario s {\n intersection\n sumocfg "a.sumocfg"\n}\nrule a: when ns_green then keep;\nrule b: when 1 + then keep;'
    with pytest.raises(TSLErrors) as caught:
        compile_source(source)
    assert lines(caught.value) == [3, 6]


def test_semantic_mistakes_in_two_rules_are_both_reported():
    source = ('rule a: when ns_green then keep;\n'
              'rule a: when ns_green then change;\n'
              'rule c: when phase_time then keep;\n')
    with pytest.raises(TSLErrors) as caught:
        compile_source(source)
    assert lines(caught.value) == [2, 3]


def test_builder_collects_whole_number_and_range_problems():
    with pytest.raises(TSLErrors) as caught:
        build_ast('scenario s {\n start_time 1.5\n routes 5..2\n}')
    assert lines(caught.value) == [2, 3]
