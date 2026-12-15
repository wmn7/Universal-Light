"""Abstract Syntax Tree, data structures that represent TSL code after it has been parsed"""
from dataclasses import dataclass, field


@dataclass
class Statement:
    keyword: str
    value: object
    line: int


@dataclass
class Block:
    kind: str               # 'scenario' or 'training'
    name: str
    parent: str = None      # set by 'extends'
    statements: list = field(default_factory=list)
    line: int = 0


@dataclass
class Dataset:
    name: str               # train / test / eval
    scenarios: list
    line: int


@dataclass
class Number:
    value: float


@dataclass
class Metric:
    name: str
    line: int


@dataclass
class Binary:
    op: str                 # + - * /  > < >= <= == !=  and or
    left: object
    right: object
    line: int


@dataclass
class Not:
    operand: object
    line: int


@dataclass
class Action:
    name: str               # keep / change / defer / extend / alert
    argument: object = None


@dataclass
class Rule:
    name: str
    priority: int
    condition: object
    actions: list
    line: int


@dataclass
class Program:
    blocks: list = field(default_factory=list)
    datasets: list = field(default_factory=list)
    rules: list = field(default_factory=list)
