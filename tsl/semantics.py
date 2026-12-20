"""what each expression means, and which ones make no sense."""
from .ast_nodes import MAX_DEPTH, ast_depth
from .errors import TSLError, TSLErrors
from .node_visitor import NodeVisitor

# Every value a rule may read, with its type.
METRICS = {
    'phase_time': 'number',          # seconds the current green has run
    'avg_wait': 'number',            # average waiting time in seconds
    'green_occupancy': 'number',     # 0..1, lanes that have green
    'red_occupancy': 'number',       # 0..1, lanes that have red
    'ns_occupancy': 'number',        # 0..1, north-south road
    'ew_occupancy': 'number',        # 0..1, east-west road
    'ns_green': 'boolean',           # north-south has green now
    'emergency_on_green': 'boolean',
    'emergency_on_red': 'boolean',
}


class TypeChecker(NodeVisitor):
    """Returns 'number' or 'boolean' for an expression, or raises TSLError."""

    def visit_Number(self, node):
        """Requires: node is a Number.
        Effects: none.
        Returns: 'number'.
        Raises: nothing."""
        return 'number'

    def visit_Metric(self, node):
        """Requires: node is a Metric.
        Effects: none.
        Returns: 'number' or 'boolean' according to METRICS[node.name].
        Raises: TSLError if node.name is not in METRICS."""
        if node.name not in METRICS:
            raise TSLError(f'unknown metric {node.name!r}. Allowed: {", ".join(METRICS)}', node.line)
        return METRICS[node.name]

    def visit_Not(self, node):
        """Requires: node is a Not.
        Effects: none.
        Returns: 'boolean' when node.operand type-checks as 'boolean'.
        Raises: TSLError if node.operand is invalid or not 'boolean'."""
        self._expect(node.operand, 'boolean', 'not', node.line)
        return 'boolean'

    def visit_Binary(self, node):
        """Requires: node is a Binary with op in ('and', 'or', '+', '-', '*', '/', '<', '>', '<=', '>=', '==', '!=').
        Effects: none.
        Returns: 'number' for arithmetic operators, 'boolean' for comparison and logical operators.
        Raises: TSLError if either operand fails type checking or has the wrong type."""
        operand = 'boolean' if node.op in ('and', 'or') else 'number'
        self._expect(node.left, operand, node.op, node.line)
        self._expect(node.right, operand, node.op, node.line)
        return 'number' if node.op in ('+', '-', '*', '/') else 'boolean'

    def _expect(self, node, wanted, op, line):
        found = self.visit(node)
        if found != wanted:
            raise TSLError(f'{op!r} needs a {wanted} but got a {found}', line)


def type_of(node):
    """Requires: node is an expression node.
    Effects: none.
    Returns: 'number' or 'boolean'.
    Raises: TSLError for an unknown metric, an operand of the wrong type, or a tree deeper than MAX_DEPTH."""
    if ast_depth(node) > MAX_DEPTH:
        raise TSLError(f'expression is nested more than {MAX_DEPTH} levels deep')
    return TypeChecker().visit(node)


def _check_rule(rule, seen):
    if rule.name in seen:
        raise TSLError(f'rule {rule.name!r} is defined twice', rule.line)
    seen.add(rule.name)
    if ast_depth(rule.condition) > MAX_DEPTH:
        raise TSLError(f'rule {rule.name!r}: the condition is nested more than {MAX_DEPTH} levels deep', rule.line)
    if type_of(rule.condition) != 'boolean':
        raise TSLError(f'rule {rule.name!r}: the condition must be true or false', rule.line)
    decisions = [a for a in rule.actions if a.name != 'alert']
    if len(decisions) != 1:
        raise TSLError(f'rule {rule.name!r} needs exactly one of keep, change, defer, extend', rule.line)
    if any(a.name == 'extend' and a.argument <= 0 for a in rule.actions):
        raise TSLError(f'rule {rule.name!r}: extend needs more than 0 seconds', rule.line)


def check_rules(rules):
    """Requires: rules is a sequence of Rule objects.
    Effects: none.
    Returns: None when every rule is valid (unique name, boolean condition within MAX_DEPTH,
        exactly one decision action, extend greater than 0).
    Raises: TSLErrors holding every problem found, sorted by line, not only the first."""
    seen, errors = set(), []
    for rule in rules:
        try:
            _check_rule(rule, seen)
        except TSLError as error:
            errors.append(error)
    if errors:
        raise TSLErrors(errors)
