class TSLError(Exception):
    """Any problem in a .tsl file. Always says which line."""
    def __init__(self, message: str, line: int = None):
        self.line = line
        super().__init__(f'line {line}: {message}' if line else message)
