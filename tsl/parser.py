"""recursive-descent parser. Tokens -> AST. Checks syntax only."""
from .ast_nodes import (MAX_DEPTH, Action, Binary, Block, Dataset, Metric,
                        Not, Number, Program, Rule, Statement)
from .errors import TSLError
from .lexer import tokenize


class Parser:
    def __init__(self, source: str):
        self.tokens = tokenize(source)
        self.pos = 0
        self.nesting = 0

    # ---- helpers ----
    def enter(self, line):
        """Requires: line is a positive int source line number.
        Effects: increments self.nesting by 1.
        Returns: None.
        Raises: TSLError if self.nesting exceeds MAX_DEPTH."""
        self.nesting += 1
        if self.nesting > MAX_DEPTH:
            raise TSLError(f'expression is nested more than {MAX_DEPTH} levels deep', line)
    @property
    def current(self):
        """Requires: self.pos < len(self.tokens).
        Effects: none.
        Returns: the current Token at self.pos without advancing.
        Raises: IndexError if self.pos is out of range."""
        return self.tokens[self.pos]

    def take(self, kind=None, text=None):
        """Requires: kind is None or a token kind str; text is None or expected token text.
        Effects: advances self.pos by 1 when the current token matches.
        Returns: the consumed Token.
        Raises: TSLError if the current token does not match kind or text."""
        token = self.current
        if (kind and token.kind != kind) or (text and token.text != text):
            expected = repr(text) if text else kind
            raise TSLError(f'expected {expected} but found {token.text or "end of file"!r}', token.line)
        self.pos += 1
        return token

    def accept(self, text):
        """Requires: text is a str.
        Effects: advances self.pos by 1 if the current token's text equals text.
        Returns: True if consumed, False otherwise.
        Raises: nothing."""
        if self.current.text == text:
            self.pos += 1
            return True
        return False

    def name(self):
        """Requires: current token starts an identifier.
        Effects: consumes one NAME token.
        Returns: the identifier text.
        Raises: TSLError if current token is not a NAME."""
        return self.take('NAME').text

    def string(self):
        """Requires: current token is a quoted STRING literal.
        Effects: consumes one STRING token.
        Returns: the unquoted string contents.
        Raises: TSLError if current token is not a STRING."""
        return self.take('STRING').text[1:-1]

    def integer(self):
        """Requires: current token is a NUMBER literal.
        Effects: consumes one NUMBER token.
        Returns: int value when the literal has no fractional part.
        Raises: TSLError if current token is not a NUMBER or is not a whole number."""
        token = self.take('NUMBER')
        value = float(token.text)
        if not value.is_integer():
            raise TSLError(f'expected a whole number, found {token.text}', token.line)
        return int(value)

    def number(self):
        """Requires: current token is a NUMBER literal.
        Effects: consumes one NUMBER token.
        Returns: float value of the token.
        Raises: TSLError if current token is not a NUMBER."""
        return float(self.take('NUMBER').text)

    def boolean(self):
        """Requires: current token is 'on' or 'off'.
        Effects: consumes one NAME token.
        Returns: True for 'on', False for 'off'.
        Raises: TSLError if token is not a NAME or not 'on'/'off'."""
        token = self.take('NAME')
        if token.text not in ('on', 'off'):
            raise TSLError(f"expected 'on' or 'off', found {token.text!r}", token.line)
        return token.text == 'on'

    def comma_list(self, item):
        """Requires: item is a zero-argument parser callable for one list element.
        Effects: consumes one or more comma-separated elements from the token stream.
        Returns: non-empty list of parsed items in source order.
        Raises: TSLError if item() fails on any element."""
        values = [item()]
        while self.accept(','):
            values.append(item())
        return values

    # ---- grammar ----
    def parse(self) -> Program:
        """Requires: nothing beyond a constructed Parser (the source was tokenized in __init__).
        Effects: moves self.pos to the EOF token.
        Returns: a mutable Program holding every block, dataset and rule in source order.
        Raises: TSLError at the first syntax problem, or if a condition is nested more than MAX_DEPTH levels."""
        program = Program()
        while self.current.kind != 'EOF':
            keyword = self.take('NAME')
            if keyword.text == 'scenario':
                program.blocks.append(self.block('scenario', self.SCENARIO, keyword.line))
            elif keyword.text == 'training':
                program.blocks.append(self.block('training', self.TRAINING, keyword.line))
            elif keyword.text == 'rule':
                program.rules.append(self.rule(keyword.line))
            elif keyword.text == 'dataset':
                name = self.name()
                self.take(text='=')
                program.datasets.append(Dataset(name, self.comma_list(self.name), keyword.line))
            else:
                raise TSLError(f"expected 'rule', 'scenario', 'training' or 'dataset', found {keyword.text!r}", keyword.line)
        return program

    def block(self, kind, table, line):
        """Requires: kind is 'scenario' or 'training'; table maps allowed keywords to value parsers; line >= 1.
        Effects: consumes the block header, optional extends clause, and braced statements.
        Returns: a Block containing parsed Statement objects in source order.
        Raises: TSLError on unexpected token or unknown block keyword."""
        block = Block(kind, self.name(), line=line)
        if self.accept('extends'):
            block.parent = self.name()
        self.take(text='{')
        while not self.accept('}'):
            keyword = self.take('NAME')
            if keyword.text not in table:
                raise TSLError(f'unknown rule {keyword.text!r} in {kind} block. '
                               f'Allowed: {", ".join(table)}', keyword.line)
            block.statements.append(Statement(keyword.text, table[keyword.text](self), keyword.line))
        return block

    # ---- decision rules ----
    def rule(self, line):
        """Requires: 'rule' keyword was just consumed; line >= 1.
        Effects: consumes the rule name, optional priority, condition, action list, and trailing ';'.
        Returns: a Rule AST node.
        Raises: TSLError on syntax error or nesting deeper than MAX_DEPTH."""
        name = self.name()
        priority = self.integer() if self.accept('priority') else 0
        self.take(text=':')
        self.take(text='when')
        condition = self.expression()
        self.take(text='then')
        actions = self.comma_list(self.action)
        self.take(text=';')
        return Rule(name, priority, condition, actions, line)

    def action(self):
        """Requires: current token starts a rule action.
        Effects: consumes the action keyword and any argument token.
        Returns: an Action AST node.
        Raises: TSLError on unknown action name or invalid argument."""
        token = self.take('NAME')
        if token.text in ('keep', 'change', 'defer'):
            return Action(token.text)
        if token.text == 'extend':
            return Action('extend', self.integer())
        if token.text == 'alert':
            return Action('alert', self.string())
        raise TSLError(f'unknown action {token.text!r}. Allowed: keep, change, defer, extend, alert', token.line)

    # Lowest precedence first: or, and, not, comparison, + -, * /
    LEVELS = (('or',), ('and',), None, ('>', '<', '>=', '<=', '==', '!='), ('+', '-'), ('*', '/'))

    def expression(self, level=0):
        """Requires: 0 <= level <= len(LEVELS); the current token starts an expression.
        Effects: consumes the tokens of one expression; self.nesting is back to its old value afterwards.
        Returns: the expression tree. Binary operators of one level group to the left.
        Raises: TSLError on a syntax problem, or when '(' and 'not' nest more than MAX_DEPTH deep.

        Base case: level == len(LEVELS) calls primary(), which takes a number, a metric name or a
            bracket, and does not call expression() until it has consumed the '('.
        Variant: the pair (tokens not yet consumed, len(LEVELS) - level), compared in that order.
            expression(level + 1) keeps the first part and lowers the second.
            The 'not' branch and the bracket case in primary() consume a token first, so the first part drops.
            Each pass of the operator loop consumes the operator token.
        Termination: the variant strictly decreases on every recursive call and cannot go below (0, 0),
            and the token list ends with EOF, so every call returns or raises.
        Stack: nesting is capped at MAX_DEPTH, so the Python stack stays inside its default limit
            (test_depth_at_limit_is_accepted)."""
        if level == len(self.LEVELS):
            return self.primary()
        operators = self.LEVELS[level]
        if operators is None:
            line = self.current.line
            if self.accept('not'):
                self.enter(line)
                node = Not(self.expression(level), line)
                self.nesting -= 1
                return node
            return self.expression(level + 1)
        node = self.expression(level + 1)
        while self.current.text in operators:
            token = self.take()
            node = Binary(token.text, node, self.expression(level + 1), token.line)
        return node

    def primary(self):
        """Requires: current token starts a primary expression (number, parenthesized expression, or metric).
        Effects: consumes one primary expression; restores self.nesting if parenthesized.
        Returns: Number, Metric, or expression AST node inside parentheses.
        Raises: TSLError on syntax error or nesting deeper than MAX_DEPTH."""
        if self.current.kind == 'NUMBER':
            return Number(self.number())
        line = self.current.line
        if self.accept('('):
            self.enter(line)
            node = self.expression()
            self.take(text=')')
            self.nesting -= 1
            return node
        token = self.take('NAME')
        return Metric(token.text, token.line)

    # ---- value parsers, one per kind of rule ----
    def files(self):
        """"a.xml", "b.xml"   or   0..4 (expands to 0.rou.xml ... 4.rou.xml)

        Requires: current token starts a file list or integer range.
        Effects: consumes either a string list or a NUMBER..NUMBER range.
        Returns: list of filename strings.
        Raises: TSLError if range bounds are non-integers, backwards, or tokens are invalid."""
        if self.current.kind == 'NUMBER':
            line = self.current.line
            first = self.integer()
            self.take('RANGE')
            last = self.integer()
            if last < first:
                raise TSLError(f'range {first}..{last} is backwards', line)
            return [f'{i}.rou.xml' for i in range(first, last + 1)]
        return self.comma_list(self.string)

    def edge_list(self):
        """Requires: current token starts a comma-separated list of edge strings.
        Effects: consumes one or more STRING tokens separated by commas.
        Returns: list of edge name strings.
        Raises: TSLError if a string token is missing."""
        return self.comma_list(self.string)

    def connection(self):
        """Requires: current token starts a hyphenated connection label followed by ':' and strings.
        Effects: consumes the label, ':', and comma-separated edge-pair strings.
        Returns: (label, edge_pairs) where label is a str and edge_pairs is a list of str.
        Raises: TSLError on malformed label, missing ':', or invalid string list."""
        label = self.name()
        while self.accept('-'):
            label += '-' + self.name()
        self.take(text=':')
        return label, self.comma_list(self.string)

    def augmentation(self):
        """Requires: current token starts an augmentation name followed by 'on' or 'off'.
        Effects: consumes two NAME tokens.
        Returns: (name, enabled) where name is a str and enabled is a bool.
        Raises: TSLError if name is missing or flag is not 'on'/'off'."""
        return self.name(), self.boolean()

    def learning_rate(self):
        """Requires: current token starts 'linear(x)' or 'constant(x)'.
        Effects: consumes the mode name, '(', number, and ')'.
        Returns: (mode, value) where mode is 'linear' or 'constant' and value is a float.
        Raises: TSLError if mode is invalid or parentheses/number are missing."""
        mode = self.take('NAME')
        if mode.text not in ('linear', 'constant'):
            raise TSLError(f"learning_rate must be linear(x) or constant(x), not {mode.text!r}", mode.line)
        self.take(text='(')
        value = self.number()
        self.take(text=')')
        return mode.text, value

    SCENARIO = {
        'intersection': name,
        'sumocfg': string,
        'nets': files,
        'routes': files,
        'start_time': integer,
        'edges': edge_list,
        'connection': connection,
    }
    TRAINING = {
        'use': name,
        'duration': integer,
        'workers': integer,
        'timesteps': integer,
        'batch_size': integer,
        'rollout_steps': integer,
        'epochs': integer,
        'learning_rate': learning_rate,
        'extractor': name,
        'features': integer,
        'augment': augmentation,
    }


def parse(source: str) -> Program:
    """Requires: source is a str.
    Effects: none.
    Returns: a mutable Program, built by the hand-written recursive-descent parser.
    Raises: TSLError at the first lexical or syntax problem, or if a condition is nested more than MAX_DEPTH levels."""
    return Parser(source).parse()
