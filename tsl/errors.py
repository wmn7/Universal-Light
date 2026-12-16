class TSLError(Exception):
    """Any problem in a .tsl file. Always says which line."""
    def __init__(self, message: str, line: int = None):
        self.line = line
        super().__init__(f'line {line}: {message}' if line else message)


class TSLErrors(TSLError):
    """Several problems found in one run. `errors` holds the TSLError objects, sorted by line.
    Being a TSLError, it is caught by every existing `except TSLError`."""
    def __init__(self, errors):
        self.errors = sorted(errors, key=lambda e: e.line or 0)
        super().__init__('\n'.join(str(e) for e in self.errors))
