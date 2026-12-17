"""The hand-written parser is the oracle: the ANTLR front end must build the same AST."""
import glob
import os
import random
import sys

import pytest

from tsl import TSLError, compile_source
from tsl.ast_builder import build_ast
from tsl.parser import parse

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = sorted(glob.glob(os.path.join(HERE, '..', 'tsl', 'examples', '*.tsl')))

METRICS = [
    'phase_time', 'avg_wait', 'green_occupancy', 'red_occupancy',
    'ns_occupancy', 'ew_occupancy', 'ns_green', 'emergency_on_green', 'emergency_on_red',
]


def same_ast(source):
    assert build_ast(source) == parse(source)


@pytest.mark.parametrize('path', EXAMPLES, ids=[os.path.basename(p) for p in EXAMPLES])
def test_example_files_give_equal_asts(path):
    same_ast(open(path, encoding='utf-8').read())


@pytest.mark.parametrize('source', [
    '',
    '# only a comment\n',
    'rule a: when ns_green then keep;',
    'rule a priority 5: when phase_time > 10 then change, alert "late";',
    'rule a: when not ns_green and emergency_on_red then extend 8;',
    'rule a: when 1 + 2 * 3 == 7 or ns_green then defer;',
    'rule a: when not 1 < 2 then keep;',
    'rule a: when phase_time-5 > 0 then keep;',
    'rule a: when ns_occupancy-ew_occupancy > 0.25 then keep;',
    'rule a: when 1e3 > 1.5 then keep;',
    'rule a: when ((ns_green)) then keep;',
    'rule a: when 10 - 3 - 2 == 5 then keep;\nrule b: when 8 / 4 / 2 == 1 then keep;',
])
def test_hand_picked_sources_give_equal_asts(source):
    same_ast(source)


def random_expression(rng, depth=0):
    kind = rng.random()
    if depth > 4 or kind < 0.25:
        return rng.choice(METRICS + [str(rng.randint(0, 30)), f'{rng.random():.2f}'])
    if kind < 0.40:
        return f'not {random_expression(rng, depth + 1)}'
    if kind < 0.55:
        return f'({random_expression(rng, depth + 1)})'
    op = rng.choice(['+', '-', '*', '/', '<', '>', '<=', '>=', '==', '!=', 'and', 'or'])
    left, right = random_expression(rng, depth + 1), random_expression(rng, depth + 1)
    if op not in ('and', 'or'):
        left, right = (f'({e})' if e.startswith('not ') else e for e in (left, right))
    return f'{left} {op} {right}'


def test_300_random_expressions_give_equal_asts():
    rng = random.Random(2026)
    for _ in range(300):
        same_ast(f'rule r: when {random_expression(rng)} then keep;')


@pytest.mark.parametrize('source', [
    'rule a when ns_green then keep;',
    'rule a: when ns_green then keep',
    'rule a: when then keep;',
    'rule a: when ns_green then fly;',
    'rule a: when 1 + then keep;',
    'rule a: when ns_green then keep; @',
    'scenario s { routes 5..2 }',
    'scenario s { start_time 1.5 }',
    'training t { augment shuffle maybe }',
])
def test_both_parsers_reject_bad_sources(source):
    with pytest.raises(TSLError):
        parse(source)
    with pytest.raises(TSLError):
        build_ast(source)


def test_compile_source_gives_same_result_with_both_parsers():
    for path in EXAMPLES:
        source = open(path, encoding='utf-8').read()
        assert compile_source(source, parser='hand') == compile_source(source, parser='antlr')


def test_known_difference_bare_not_inside_arithmetic():
    source = 'rule a: when 1 + not ns_green > 0 then keep;'
    for parser in ('hand', 'antlr'):
        with pytest.raises(TSLError):
            compile_source(source, parser=parser)


def test_missing_antlr_runtime_gives_a_clear_message(monkeypatch):
    monkeypatch.setitem(sys.modules, 'antlr4', None)
    monkeypatch.delitem(sys.modules, 'tsl.ast_builder', raising=False)
    with pytest.raises(ImportError, match='antlr4-python3-runtime'):
        compile_source('rule a: when ns_green then keep;')
    assert len(compile_source('rule a: when ns_green then keep;', parser='hand')['rules']) == 1
