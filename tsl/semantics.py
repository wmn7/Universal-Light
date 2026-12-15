"""what each expression means, and which ones make no sense."""
from .ast_nodes import MAX_DEPTH, Binary, Metric, Not, Number, ast_depth
from .errors import TSLError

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


def type_of(node):
    if isinstance(node, Number):
        return 'number'
    if isinstance(node, Metric):
        if node.name not in METRICS:
            raise TSLError(f'unknown metric {node.name!r}. Allowed: {", ".join(METRICS)}', node.line)
        return METRICS[node.name]
    if isinstance(node, Not):
        _expect(node.operand, 'boolean', 'not', node.line)
        return 'boolean'
    assert isinstance(node, Binary)
    operand = 'boolean' if node.op in ('and', 'or') else 'number'
    _expect(node.left, operand, node.op, node.line)
    _expect(node.right, operand, node.op, node.line)
    return 'number' if node.op in ('+', '-', '*', '/') else 'boolean'


def _expect(node, wanted, op, line):
    found = type_of(node)
    if found != wanted:
        raise TSLError(f'{op!r} needs a {wanted} but got a {found}', line)


def check_rules(rules):
    seen = set()
    for rule in rules:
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
