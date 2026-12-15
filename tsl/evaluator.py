"""execute the rules on one snapshot of traffic."""
import operator

from .ast_nodes import Metric, Not, Number
from .errors import TSLError
from .semantics import METRICS

OPERATORS = {
    '+': operator.add, '-': operator.sub, '*': operator.mul, '/': operator.truediv,
    '>': operator.gt, '<': operator.lt, '>=': operator.ge, '<=': operator.le,
    '==': operator.eq, '!=': operator.ne,
}


def evaluate(node, values):
    """Walk the AST and compute its value."""
    if isinstance(node, Number):
        return node.value
    if isinstance(node, Metric):
        return values[node.name]
    if isinstance(node, Not):
        return not evaluate(node.operand, values)
    if node.op == 'and':
        return evaluate(node.left, values) and evaluate(node.right, values)
    if node.op == 'or':
        return evaluate(node.left, values) or evaluate(node.right, values)
    left, right = evaluate(node.left, values), evaluate(node.right, values)
    if node.op == '/' and right == 0:
        raise TSLError('division by zero', node.line)
    return OPERATORS[node.op](left, right)


def check_input(values):
    for name, kind in METRICS.items():
        if name not in values:
            raise TSLError(f'input is missing {name!r}')
        if isinstance(values[name], bool) != (kind == 'boolean') or not isinstance(values[name], (int, float)):
            raise TSLError(f'input {name!r} must be a {kind}')
    for name in values:
        if name not in METRICS:
            raise TSLError(f'input has unknown metric {name!r}')


def decide(rules, values):
    """Highest priority true rule wins; on a tie, the one written first.
    If no rule is true, the decision is left to the RL agent (defer)."""
    check_input(values)
    matched = [r for r in rules if evaluate(r.condition, values)]
    if not matched:
        return dict(matched=[], winner=None, actions=['defer'])
    winner = max(matched, key=lambda r: r.priority)   # max keeps the first on ties
    actions = [a.name if a.argument is None else f'{a.name} {a.argument!r}' for a in winner.actions]
    return dict(matched=[r.name for r in matched], winner=winner.name, actions=actions)
