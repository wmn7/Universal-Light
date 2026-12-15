# TSL (Traffic Signal Language): what was added and how to use it

Everything is in the new `tsl/` folder. No existing project file was changed.

## Files

| File | What it does |
| --- | --- |
| `examples/unitsa.tsl` | A program written in TSL: the project's road networks and training runs |
| `lexer.py` | Splits the text into tokens (names, strings, numbers, symbols) |
| `parser.py` | Checks grammar and builds a tree (recursive descent) |
| `ast_nodes.py` | The shapes of the tree: Program, Block, Statement, Dataset |
| `compiler.py` | Checks meaning (missing rules, bad values, missing files) and produces Python dicts |
| `errors.py` | One error type that carries the line number |
| `__main__.py` | The `check` and `show` commands |
| `__init__.py` | Makes `from tsl import compile_file` work |
| `runner.py` | Starts PPO training from a `.tsl` file |
| `test_tsl.py` | Automated tests |

## Commands (run from the project root)

    python -m tsl check tsl/examples/unitsa.tsl     # validate
    python -m tsl show  tsl/examples/unitsa.tsl     # print the compiled data
    python -m pytest tsl                            # run tests (needs pytest)
    python -m tsl.runner tsl/examples/unitsa.tsl baseline   # train

`check`, `show` and the tests need only Python (plus pytest for tests).
`runner` also needs SUMO, TSHub, torch and stable-baselines3. It has NOT been run yet.

## Using it from Python (for the refactor)

    from tsl import compile_file
    config = compile_file('tsl/examples/unitsa.tsl', 'sumo_datasets')
    TRAIN_SUMO_CONFIG = config['datasets']['train']

## Writing your own

Add a `scenario` block, list it in a `dataset`, then run `check`.
Use `extends` to copy a block and write only what differs. `#` starts a comment.

## Adding a new rule

1. `parser.py`: add the keyword to `SCENARIO` or `TRAINING` with its value parser.
2. `compiler.py`: add validation and put it in the output.
3. `runner.py`: use the value, if training needs it.
4. `test_tsl.py`: add a good case and a bad case.

## Decision rules (added)

| File | What it does |
| --- | --- |
| `examples/rules.tsl` | 13 traffic signal rules |
| `examples/cases.json` | 6 made-up traffic situations |
| `semantics.py` | Rejects unknown metrics and wrong types |
| `evaluator.py` | Executes the rules and picks the winner |
| `test_rules.py` | Tests for the rules |

    python -m tsl check tsl/examples/rules.tsl
    python -m tsl run   tsl/examples/rules.tsl tsl/examples/cases.json

The evaluator is not connected to the live SUMO simulation.

## Test in SUMO

    python -m tsl.sumo_test

Needs SUMO and SUMO_HOME. Written without access to SUMO, so not yet run in it.
`tsl/replay.py` is the simplified model that needs no SUMO.
