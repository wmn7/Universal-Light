"""Visitor base class: dispatches on the node's class name, so no isinstance chains."""
from .errors import TSLError


class NodeVisitor:
    def visit(self, node):
        """Requires: node is an AST node instance.
        Effects: delegates to visit_<ClassName>(node) on self, or generic_visit(node) if absent.
        Returns: whatever the matched visitor method returns.
        Raises: TSLError if no visit method exists and generic_visit is not overridden; or any error raised by the visitor."""
        method = getattr(self, 'visit_' + type(node).__name__, self.generic_visit)
        return method(node)

    def generic_visit(self, node):
        """Requires: node is an AST node instance.
        Effects: none.
        Returns: never returns normally.
        Raises: TSLError naming the unhandled node class."""
        raise TSLError(f'no visit method for {type(node).__name__}')
