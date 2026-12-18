"""execute the rules on one snapshot of traffic."""
import operator

from .ast_nodes import MAX_DEPTH, ast_depth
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

    Base case: Number and Metric (visit_Number, visit_Metric) return without recursing.
    Variant: the number of nodes in the tree being visited.
    Termination: every recursive call receives a strict child of the node being visited, so the variant
        drops by at least one per call and cannot go below 1. A finite tree therefore ends the recursion.
    Stack: evaluate() refuses a tree deeper than MAX_DEPTH, so the recursion also stays inside Python's limit."""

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
    """Requires: node is an expression node (Number, Metric, Binary, Not); values holds the nine metrics
        with the right types (decide() checks that, this function does not).
    Effects: none.
    Returns: the value of the expression: a float or a bool.
    Raises: TSLError if the tree is deeper than MAX_DEPTH, on division by zero, or on a node with no visit method."""
    if ast_depth(node) > MAX_DEPTH:
        raise TSLError(f'expression is nested more than {MAX_DEPTH} levels deep')
    return Evaluator(values).visit(node)


def check_input(values):
    """Requires: values is a mapping.
    Effects: none.
    Returns: None.
    Raises: TSLError if one of the nine metrics is missing, has the wrong type (a plain int or float for a
        number, a bool for a boolean; numpy scalars are rejected), or if there is an unknown name."""
    for name, kind in METRICS.items():
        if name not in values:
            raise TSLError(f'input is missing {name!r}')
        if isinstance(values[name], bool) != (kind == 'boolean') or not isinstance(values[name], (int, float)):
            raise TSLError(f'input {name!r} must be a {kind}')
    for name in values:
        if name not in METRICS:
            raise TSLError(f'input has unknown metric {name!r}')


def decide(rules, values):
    """Requires: rules is a sequence of checked Rule objects (from compile_source); values passes check_input.
    Effects: none; neither rules nor values is changed.
    Returns: {'matched': names of every true rule in source order, 'winner': the name of the highest
        priority true rule (the earlier one on a tie) or None, 'actions': that rule's actions written
        as 'keep', 'extend 10', 'alert "text"'}. With no true rule: no match, no winner, actions == ['defer'].
    Raises: TSLError from check_input, or from evaluate (division by zero, tree too deep)."""
    check_input(values)
    matched = [r for r in rules if evaluate(r.condition, values)]
    if not matched:
        return dict(matched=[], winner=None, actions=['defer'])
    winner = max(matched, key=lambda r: r.priority)   # max keeps the first on ties
    actions = [a.name if a.argument is None else f'{a.name} {a.argument!r}' for a in winner.actions]
    return dict(matched=[r.name for r in matched], winner=winner.name, actions=actions)
