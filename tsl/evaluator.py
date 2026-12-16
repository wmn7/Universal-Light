"""execute the rules on one snapshot of traffic."""
import operator

from .errors import TSLError
from .node_visitor import NodeVisitor
from .semantics import METRICS

OPERATORS = {
    '+': operator.add, '-': operator.sub, '*': operator.mul, '/': operator.truediv,
    '>': operator.gt, '<': operator.lt, '>=': operator.ge, '<=': operator.le,
    '==': operator.eq, '!=': operator.ne,
}


class Evaluator(NodeVisitor):
    """Computes the value of an expression tree for one snapshot of the nine metrics.

    Termination: every recursive call receives a strict child of the node being visited, so
        the number of nodes in the argument drops by at least one per call. Number and Metric
        are the base cases. A finite tree therefore ends the recursion."""

    def __init__(self, values):
        self.values = values

    def visit_Number(self, node):
        return node.value

    def visit_Metric(self, node):
        return self.values[node.name]

    def visit_Not(self, node):
        return not self.visit(node.operand)

    def visit_Binary(self, node):
        if node.op == 'and':
            return self.visit(node.left) and self.visit(node.right)
        if node.op == 'or':
            return self.visit(node.left) or self.visit(node.right)
        left, right = self.visit(node.left), self.visit(node.right)
        if node.op == '/' and right == 0:
            raise TSLError('division by zero', node.line)
        return OPERATORS[node.op](left, right)


def evaluate(node, values):
    """Walk the AST and compute its value."""
    return Evaluator(values).visit(node)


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
