"""Every public TSL entry point states Requires, Effects, Returns and Raises (Person 1)."""
import ast
import os

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tsl')
KEYS = ('Requires:', 'Effects:', 'Returns:', 'Raises:')

PUBLIC = [
    ('lexer.py', 'tokenize'),
    ('parser.py', 'parse'),
    ('parser.py', 'Parser.parse'),
    ('parser.py', 'Parser.expression'),
    ('ast_builder.py', 'build_ast'),
    ('compiler.py', 'compile_source'),
    ('compiler.py', 'compile_file'),
    ('evaluator.py', 'evaluate'),
    ('evaluator.py', 'decide'),
    ('evaluator.py', 'check_input'),
    ('semantics.py', 'type_of'),
    ('semantics.py', 'check_rules'),
    ('ast_nodes.py', 'Program.freeze'),
]


def docstring_of(filename, dotted):
    with open(os.path.join(ROOT, filename), encoding='utf-8') as handle:
        node = ast.parse(handle.read())
    for part in dotted.split('.'):
        node = next(n for n in ast.iter_child_nodes(node)
                    if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == part)
    return ast.get_docstring(node) or ''


@pytest.mark.parametrize('filename, name', PUBLIC)
def test_contract_has_all_four_parts(filename, name):
    doc = docstring_of(filename, name)
    missing = [key for key in KEYS if key not in doc]
    assert not missing, f'{filename}:{name} is missing {missing}'


@pytest.mark.parametrize('filename, name', [('parser.py', 'Parser.expression'), ('evaluator.py', 'Evaluator')])
def test_recursive_code_states_its_base_case_and_why_it_ends(filename, name):
    doc = docstring_of(filename, name)
    assert 'Base case' in doc and 'Termination' in doc and 'Variant' in doc
