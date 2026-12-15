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
        self.nesting += 1
        if self.nesting > MAX_DEPTH:
            raise TSLError(f'expression is nested more than {MAX_DEPTH} levels deep', line)
    @property
    def current(self):
        return self.tokens[self.pos]

    def take(self, kind=None, text=None):
        token = self.current
        if (kind and token.kind != kind) or (text and token.text != text):
            expected = repr(text) if text else kind
            raise TSLError(f'expected {expected} but found {token.text or "end of file"!r}', token.line)
        self.pos += 1
        return token

    def accept(self, text):
        if self.current.text == text:
            self.pos += 1
            return True
        return False

    def name(self):
        return self.take('NAME').text

    def string(self):
        return self.take('STRING').text[1:-1]

    def integer(self):
        token = self.take('NUMBER')
        value = float(token.text)
        if not value.is_integer():
            raise TSLError(f'expected a whole number, found {token.text}', token.line)
        return int(value)

    def number(self):
        return float(self.take('NUMBER').text)

    def boolean(self):
        token = self.take('NAME')
        if token.text not in ('on', 'off'):
            raise TSLError(f"expected 'on' or 'off', found {token.text!r}", token.line)
        return token.text == 'on'

    def comma_list(self, item):
        values = [item()]
        while self.accept(','):
            values.append(item())
        return values

    # ---- grammar ----
    def parse(self) -> Program:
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
        """"a.xml", "b.xml"   or   0..4 (expands to 0.rou.xml ... 4.rou.xml)"""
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
        return self.comma_list(self.string)

    def connection(self):
        label = self.name()
        while self.accept('-'):
            label += '-' + self.name()
        self.take(text=':')
        return label, self.comma_list(self.string)

    def augmentation(self):
        return self.name(), self.boolean()

    def learning_rate(self):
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
    return Parser(source).parse()
