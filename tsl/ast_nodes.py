"""Abstract Syntax Tree, data structures that represent TSL code after it has been parsed"""
from dataclasses import dataclass, field

MAX_DEPTH = 100
ACTION_NAMES = ('keep', 'change', 'defer', 'extend', 'alert')


@dataclass
class Statement:
    keyword: str
    value: object
    line: int


@dataclass
class Block:
    kind: str
    name: str
    parent: str = None
    statements: list = field(default_factory=list)
    line: int = 0


@dataclass
class Dataset:
    name: str
    scenarios: list
    line: int


@dataclass(frozen=True)
class Number:
    value: float


@dataclass(frozen=True)
class Metric:
    name: str
    line: int


@dataclass(frozen=True)
class Binary:
    op: str
    left: object
    right: object
    line: int


@dataclass(frozen=True)
class Not:
    operand: object
    line: int


EXPRESSIONS = (Number, Metric, Binary, Not)


@dataclass(frozen=True)
class Action:
    name: str
    argument: object = None

    def __post_init__(self):
        assert self._check_rep()

    def _check_rep(self):
        assert self.name in ACTION_NAMES, f'unknown action {self.name!r}'
        if self.name == 'extend':
            assert isinstance(self.argument, int) and not isinstance(self.argument, bool)
        elif self.name == 'alert':
            assert isinstance(self.argument, str)
        else:
            assert self.argument is None
        return True


@dataclass(frozen=True)
class Rule:
    """One decision rule.

    AF(name, priority, condition, actions) = "if condition is true, this rule may fire;
        among the true rules the highest priority wins; firing means doing every action".
    RI: name is a non-empty str; priority is an int; condition is an expression node;
        actions is a non-empty tuple of Action; line is an int >= 0.
    Rep exposure: every field is immutable (frozen dataclass, tuple, frozen nodes).
    """
    name: str
    priority: int
    condition: object
    actions: tuple
    line: int

    def __post_init__(self):
        object.__setattr__(self, 'actions', tuple(self.actions))
        assert self._check_rep()

    def _check_rep(self):
        assert isinstance(self.name, str) and self.name, 'RI1: name'
        assert isinstance(self.priority, int) and not isinstance(self.priority, bool), 'RI2: priority'
        assert isinstance(self.condition, EXPRESSIONS), 'RI3: condition'
        assert self.actions and all(isinstance(a, Action) for a in self.actions), 'RI4: actions'
        assert isinstance(self.line, int) and self.line >= 0, 'RI5: line'
        return True


@dataclass
class Program:
    """A parsed TSL source.

    AF(blocks, datasets, rules) = the scenario/training blocks, dataset declarations and
        decision rules of one source text, each in source order.
    RI: blocks, datasets and rules are all lists (a builder, being filled by a parser) or
        all tuples (frozen); they hold only Block, Dataset and Rule objects.
        A frozen Program also has: unique rule names, exactly one non-alert action per rule,
        and every extend argument greater than 0.
    """
    blocks: list = field(default_factory=list)
    datasets: list = field(default_factory=list)
    rules: list = field(default_factory=list)

    def _check_rep(self):
        containers = (self.blocks, self.datasets, self.rules)
        assert all(isinstance(c, list) for c in containers) or all(isinstance(c, tuple) for c in containers), 'RI1'
        assert all(isinstance(b, Block) for b in self.blocks), 'RI2: blocks'
        assert all(isinstance(d, Dataset) for d in self.datasets), 'RI2: datasets'
        assert all(isinstance(r, Rule) for r in self.rules), 'RI2: rules'
        if isinstance(self.rules, tuple):
            assert len({r.name for r in self.rules}) == len(self.rules), 'RI3: duplicate rule name'
            for rule in self.rules:
                decisions = [a for a in rule.actions if a.name != 'alert']
                assert len(decisions) == 1, f'RI4: rule {rule.name!r} needs one decision action'
                assert all(a.argument > 0 for a in rule.actions if a.name == 'extend'), 'RI5: extend'
        return True

    def __setattr__(self, name, value):
        if self.__dict__.get('_frozen'):
            raise AttributeError('a frozen Program cannot be changed')
        object.__setattr__(self, name, value)

    def freeze(self):
        """Requires: check_rules(self.rules) has passed.
        Effects: none; self stays a builder and can still be changed.
        Returns: a new Program whose three collections are tuples and whose attributes cannot be reassigned.
            Block and Dataset objects are shared with self (known limit: they never leave compile_source).
        Raises: AssertionError if the representation invariant of self or of the result is broken."""
        assert self._check_rep()
        frozen = Program(tuple(self.blocks), tuple(self.datasets), tuple(self.rules))
        assert frozen._check_rep()
        object.__setattr__(frozen, '_frozen', True)
        return frozen


def ast_depth(node):
    """Number of operator levels above the deepest leaf (a lone metric or number has depth 0).
    Iterative on purpose: it must not itself overflow the stack.

    Requires: node is a finite expression AST node (Number, Metric, Binary, or Not).
    Effects: none.
    Returns: non-negative int equal to the longest path of Binary/Not nodes from node to a leaf.
    Raises: nothing."""
    deepest, stack = 0, [(node, 0)]
    while stack:
        current, depth = stack.pop()
        deepest = max(deepest, depth)
        if isinstance(current, Binary):
            stack.append((current.left, depth + 1))
            stack.append((current.right, depth + 1))
        elif isinstance(current, Not):
            stack.append((current.operand, depth + 1))
    return deepest
