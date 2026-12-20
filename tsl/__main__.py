"""Command line:
    python -m tsl check FILE              validate a .tsl file
    python -m tsl show  FILE              print the AST and compiled data
    python -m tsl run   FILE CASES.json   execute the rules on sample traffic
"""
import json
import os
import sys
from dataclasses import asdict

from . import TSLError, compile_file
from .evaluator import decide

DATA_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'sumo_datasets')


def main(argv):
    """Requires: argv is a list of CLI argument strings (excluding program name).
    Effects: reads the specified TSL file (and JSON cases for 'run') and writes output to stdout.
    Returns: exit status int (0 on success, 1 on TSL/IO/JSON error, 2 on invalid CLI usage).
    Raises: nothing (catches TSLError, OSError, and ValueError)."""
    wanted = {'check': 2, 'show': 2, 'run': 3}
    if not argv or wanted.get(argv[0]) != len(argv):
        print(__doc__)
        return 2
    command, path = argv[0], argv[1]
    try:
        result = compile_file(path, DATA_ROOT)
        if command == 'run':
            with open(argv[2], encoding='utf-8') as handle:
                cases = json.load(handle)
            for case in cases:
                print(f"Case: {case['name']}")
                print('  input   : ' + ', '.join(f'{k}={v}' for k, v in case['input'].items()))
                outcome = decide(result['rules'], case['input'])
                print('  matched : ' + (', '.join(outcome['matched']) or 'none'))
                print(f"  winner  : {outcome['winner'] or 'none'}")
                print('  decision: ' + ', '.join(outcome['actions']))
                print()
        elif command == 'show':
            result['rules'] = [asdict(r) for r in result['rules']]
            print(json.dumps(result, indent=2))
        else:
            print('OK: ' + ', '.join(f'{len(v)} {k}' for k, v in result.items()))
    except (TSLError, OSError, ValueError) as error:
        print(f'error: {error}')
        return 1
    return 0


sys.exit(main(sys.argv[1:]))
