"""ANTLR front end: source text -> parse tree -> the same AST the hand-written parser builds."""
import re

from antlr4 import CommonTokenStream, InputStream, Token
from antlr4.error.ErrorListener import ErrorListener
from antlr4.error.ErrorStrategy import DefaultErrorStrategy
from antlr4.tree.Tree import TerminalNode

from .ast_nodes import (
    MAX_DEPTH,
    Action,
    Binary,
    Block,
    Dataset,
    Metric,
    Not,
    Number,
    Program,
    Rule,
    Statement,
)
from .errors import TSLError, TSLErrors
from .gen.TSLLexer import TSLLexer
from .gen.TSLParser import TSLParser
from .gen.TSLVisitor import TSLVisitor

ACTION_WORDS = {'keep', 'change', 'defer', 'extend', 'alert'}


def _literal(recognizer, token_type):
    names = recognizer.literalNames
    if 0 < token_type < len(names) and names[token_type] != '<INVALID>':
        return names[token_type].strip("'")
    return None


def friendly_message(recognizer, symbol, msg):
    """Requires: recognizer is an ANTLR lexer/parser; symbol is the offending Token or None; msg is ANTLR's message str.
    Effects: none.
    Returns: human-readable error message matching the hand parser's wording where applicable.
    Raises: nothing."""
    lexer_error = re.match(r"token recognition error at: '(.*)'", msg, re.S)
    if lexer_error:
        return f'unexpected character {lexer_error.group(1)[0]!r}'
    if symbol is None or msg.startswith('missing'):
        return msg
    try:
        expected = list(recognizer.getExpectedTokens())
    except Exception:
        return msg
    found = 'end of file' if symbol.type == Token.EOF else symbol.text
    names = set()
    for token_type in expected:
        if token_type == Token.EOF:
            names.add('end of file')
        elif _literal(recognizer, token_type) is not None:
            names.add(_literal(recognizer, token_type))
        else:
            names.add(recognizer.symbolicNames[token_type])
    if {'on', 'off'} <= names:
        return f"expected 'on' or 'off', found {found!r}"
    if ACTION_WORDS <= names:
        return f'unknown action {found!r}. Allowed: keep, change, defer, extend, alert'
    if {'linear', 'constant'} <= names:
        return f"learning_rate must be linear(x) or constant(x), not {found!r}"
    if ';' in names:
        return f"expected ';' but found {found!r}"
    if {'scenario', 'training', 'dataset', 'rule'} <= names:
        return f"expected 'rule', 'scenario', 'training' or 'dataset', found {found!r}"
    for kind, marker in (('scenario', 'intersection'), ('training', 'duration')):
        if marker in names and '}' in names:
            allowed = [
                _literal(recognizer, t)
                for t in expected
                if _literal(recognizer, t) not in (None, '}')
            ]
            return f'unknown rule {found!r} in {kind} block. Allowed: {", ".join(allowed)}'
    if len(names) <= 4:
        return f"expected {' or '.join(sorted(names))} but found {found!r}"
    return f'unexpected {found!r}'


class CollectingListener(ErrorListener):
    def __init__(self):
        super().__init__()
        self.errors = []

    def syntaxError(self, recognizer, offendingSymbol, line, column, msg, e):
        """Requires: line is a non-negative int; msg is a str from ANTLR.
        Effects: appends a TSLError with a friendly message and line to self.errors.
        Returns: None.
        Raises: nothing."""
        self.errors.append(TSLError(friendly_message(recognizer, offendingSymbol, msg), line))


class SyncStrategy(DefaultErrorStrategy):
    def recover(self, recognizer, e):
        """Requires: recognizer is a TSLParser; e is an ANTLR RecognitionException.
        Effects: consumes tokens up to and including the next ';' or '}' (or stops at EOF).
        Returns: None.
        Raises: nothing."""
        stream = recognizer.getInputStream()
        while stream.LA(1) not in (Token.EOF, TSLParser.SEMI, TSLParser.RBRACE):
            recognizer.consume()
        if stream.LA(1) != Token.EOF:
            recognizer.consume()


class AstBuilder(TSLVisitor):
    def __init__(self):
        self.errors = []

    def _fail(self, message, line):
        self.errors.append(TSLError(message, line))

    def _integer(self, node):
        text = node.getText()
        value = float(text)
        if not value.is_integer():
            self._fail(f'expected a whole number, found {text}', node.symbol.line)
            return 0
        return int(value)

    @staticmethod
    def _string(node):
        return node.getText()[1:-1]

    def _strings(self, ctx):
        return [self._string(t) for t in ctx.STRING()]

    def visitProgram(self, ctx):
        """Requires: ctx is a TSLParser.ProgramContext with no syntax errors.
        Effects: none (records semantic build errors on self.errors if any).
        Returns: mutable Program holding parsed blocks, datasets, and rules in source order.
        Raises: nothing."""
        program = Program()
        for child in ctx.getChildren():
            if isinstance(child, TerminalNode):
                continue
            node = self.visit(child)
            if isinstance(node, Block):
                program.blocks.append(node)
            elif isinstance(node, Dataset):
                program.datasets.append(node)
            else:
                program.rules.append(node)
        return program

    def visitScenario(self, ctx):
        """Requires: ctx is a TSLParser.ScenarioContext.
        Effects: appends any integer/range errors in statements to self.errors.
        Returns: Block of kind 'scenario'.
        Raises: nothing."""
        ids = ctx.ID()
        parent = ids[1].getText() if len(ids) > 1 else None
        statements = [self._scenario_statement(s) for s in ctx.scen_stmt()]
        return Block('scenario', ids[0].getText(), parent, statements, ctx.start.line)

    def _scenario_statement(self, ctx):
        keyword = ctx.start.text
        if keyword == 'intersection':
            value = ctx.ID().getText()
        elif keyword == 'sumocfg':
            value = self._string(ctx.STRING())
        elif keyword in ('nets', 'routes'):
            value = self._files(ctx.files())
        elif keyword == 'start_time':
            value = self._integer(ctx.NUMBER())
        elif keyword == 'edges':
            value = self._strings(ctx.string_list())
        else:
            label = ''.join(child.getText() for child in ctx.label().getChildren())
            value = (label, self._strings(ctx.string_list()))
        return Statement(keyword, value, ctx.start.line)

    def _files(self, ctx):
        if ctx.RANGE() is None:
            return self._strings(ctx.string_list())
        first_node, last_node = ctx.NUMBER()
        first, last = self._integer(first_node), self._integer(last_node)
        if last < first:
            self._fail(f'range {first}..{last} is backwards', ctx.start.line)
            return []
        return [f'{i}.rou.xml' for i in range(first, last + 1)]

    def visitDataset(self, ctx):
        """Requires: ctx is a TSLParser.DatasetContext.
        Effects: none.
        Returns: Dataset holding its name, scenario name list, and start line.
        Raises: nothing."""
        ids = ctx.ID()
        return Dataset(ids[0].getText(), [t.getText() for t in ids[1:]], ctx.start.line)

    def visitTraining(self, ctx):
        """Requires: ctx is a TSLParser.TrainingContext.
        Effects: appends any non-integer errors in statements to self.errors.
        Returns: Block of kind 'training'.
        Raises: nothing."""
        ids = ctx.ID()
        parent = ids[1].getText() if len(ids) > 1 else None
        statements = [self._training_statement(s) for s in ctx.train_stmt()]
        return Block('training', ids[0].getText(), parent, statements, ctx.start.line)

    def _training_statement(self, ctx):
        keyword = ctx.start.text
        if keyword in ('use', 'extractor'):
            value = ctx.ID().getText()
        elif keyword == 'learning_rate':
            value = (ctx.lr_mode().getText(), float(ctx.NUMBER().getText()))
        elif keyword == 'augment':
            value = (ctx.ID().getText(), ctx.getChild(2).getText() == 'on')
        else:
            value = self._integer(ctx.NUMBER())
        return Statement(keyword, value, ctx.start.line)

    def visitRule_decl(self, ctx):
        """Requires: ctx is a TSLParser.Rule_declContext.
        Effects: appends a TSLError to self.errors if priority is not a whole number.
        Returns: Rule AST node.
        Raises: AssertionError if Rule representation invariants fail."""
        priority = self._integer(ctx.NUMBER()) if ctx.NUMBER() is not None else 0
        actions = [self.visit(a) for a in ctx.action()]
        return Rule(ctx.ID().getText(), priority, self.visit(ctx.expr()), actions, ctx.start.line)

    def visitAction(self, ctx):
        """Requires: ctx is a TSLParser.ActionContext.
        Effects: appends a TSLError to self.errors if an extend argument is not a whole number.
        Returns: Action AST node.
        Raises: AssertionError if Action representation invariants fail."""
        name = ctx.start.text
        if name == 'extend':
            return Action('extend', self._integer(ctx.NUMBER()))
        if name == 'alert':
            return Action('alert', self._string(ctx.STRING()))
        return Action(name)

    def _binary(self, ctx):
        return Binary(ctx.op.text, self.visit(ctx.expr(0)), self.visit(ctx.expr(1)), ctx.op.line)

    visitMulDiv = visitAddSub = visitCompare = _binary

    def visitAndExpr(self, ctx):
        """Requires: ctx is a TSLParser.AndExprContext with two child expressions.
        Effects: none.
        Returns: Binary('and', left, right, line).
        Raises: nothing."""
        return Binary('and', self.visit(ctx.expr(0)), self.visit(ctx.expr(1)), ctx.AND().symbol.line)

    def visitOrExpr(self, ctx):
        """Requires: ctx is a TSLParser.OrExprContext with two child expressions.
        Effects: none.
        Returns: Binary('or', left, right, line).
        Raises: nothing."""
        return Binary('or', self.visit(ctx.expr(0)), self.visit(ctx.expr(1)), ctx.OR().symbol.line)

    def visitNotExpr(self, ctx):
        """Requires: ctx is a TSLParser.NotExprContext with one child expression.
        Effects: none.
        Returns: Not(operand, line).
        Raises: nothing."""
        return Not(self.visit(ctx.expr()), ctx.start.line)

    def visitParens(self, ctx):
        """Requires: ctx is a TSLParser.ParensContext.
        Effects: none.
        Returns: AST node of the inner expression.
        Raises: nothing."""
        return self.visit(ctx.expr())

    def visitNumberLit(self, ctx):
        """Requires: ctx is a TSLParser.NumberLitContext.
        Effects: none.
        Returns: Number(float_value).
        Raises: nothing."""
        return Number(float(ctx.NUMBER().getText()))

    def visitMetricRef(self, ctx):
        """Requires: ctx is a TSLParser.MetricRefContext.
        Effects: none.
        Returns: Metric(name, line).
        Raises: nothing."""
        return Metric(ctx.ID().getText(), ctx.start.line)


def _check_nesting(token_stream):
    depth = nots = 0
    for token in token_stream.tokens:
        if token.type == TSLParser.LPAREN:
            depth += 1
        elif token.type == TSLParser.RPAREN:
            depth = max(0, depth - 1)
        nots = nots + 1 if token.type == TSLParser.NOT else 0
        if depth > MAX_DEPTH or nots > MAX_DEPTH:
            raise TSLError(f'expression is nested more than {MAX_DEPTH} levels deep', token.line)


def build_ast(source: str) -> Program:
    """Parse TSL source with the ANTLR parser.

    Requires: source is a str.
    Effects: none.
    Returns: the Program (mutable, as the hand parser returns it).
    Raises: TSLErrors holding every syntax problem found, or every problem the builder found;
        TSLError if the nesting is deeper than MAX_DEPTH.
    """
    listener = CollectingListener()
    lexer = TSLLexer(InputStream(source))
    lexer.removeErrorListeners()
    lexer.addErrorListener(listener)
    stream = CommonTokenStream(lexer)
    parser = TSLParser(stream)
    parser.removeErrorListeners()
    parser.addErrorListener(listener)
    parser._errHandler = SyncStrategy()
    try:
        stream.fill()
        _check_nesting(stream)
        tree = parser.program()
        if listener.errors:
            raise TSLErrors(listener.errors)
        builder = AstBuilder()
        program = builder.visit(tree)
    except RecursionError:
        raise TSLError('expression is nested too deeply')
    if builder.errors:
        raise TSLErrors(builder.errors)
    return program
