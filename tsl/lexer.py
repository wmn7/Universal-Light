"""Lexer to turn TSL source text into a list of tokens."""
import re
from dataclasses import dataclass

from .errors import TSLError

TOKEN_SPEC = [
    ('COMMENT', r'#[^\n]*'),
    ('NEWLINE', r'\n'),
    ('SPACE',   r'[ \t\r]+'),
    ('STRING',  r'"[^"\n]*"'),
    ('RANGE',   r'\.\.'),
    ('NUMBER',  r'\d+(?:\.\d+)?(?:[eE][+-]?\d+)?'),
    ('NAME',    r'[A-Za-z_][A-Za-z0-9_]*'),
    ('SYMBOL',  r'>=|<=|==|!=|[{}(),:=<>;+\-*/]'),
    ('BAD',     r'.'),
]
MASTER = re.compile('|'.join(f'(?P<{kind}>{pattern})' for kind, pattern in TOKEN_SPEC))


@dataclass
class Token:
    kind: str
    text: str
    line: int


def tokenize(source: str):
    """Requires: source is a str.
    Effects: none.
    Returns: the list of Tokens in source order, comments and spaces dropped, ending with one EOF token.
    Raises: TSLError (with the line) on a character that belongs to no token."""
    tokens, line = [], 1
    for match in MASTER.finditer(source):
        kind, text = match.lastgroup, match.group()
        if kind == 'NEWLINE':
            line += 1
        elif kind in ('SPACE', 'COMMENT'):
            continue
        elif kind == 'BAD':
            raise TSLError(f'unexpected character {text!r}', line)
        else:
            tokens.append(Token(kind, text, line))
    tokens.append(Token('EOF', '', line))
    return tokens
