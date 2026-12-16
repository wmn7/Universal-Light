"""Visitor base class: dispatches on the node's class name, so no isinstance chains."""
from .errors import TSLError


class NodeVisitor:
    def visit(self, node):
        method = getattr(self, 'visit_' + type(node).__name__, self.generic_visit)
        return method(node)

    def generic_visit(self, node):
        raise TSLError(f'no visit method for {type(node).__name__}')
