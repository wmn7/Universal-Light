"""Step 3: check the meaning of the AST and turn it into plain Python data."""
import os

from .errors import TSLError
from .parser import parse
from .semantics import check_rules

REPEATABLE = {'connection', 'augment'}
REQUIRED_SCENARIO = ('intersection', 'sumocfg', 'nets', 'routes', 'edges', 'connection')
REQUIRED_TRAINING = ('use', 'duration', 'workers', 'timesteps', 'batch_size',
                     'rollout_steps', 'epochs', 'learning_rate', 'extractor', 'features')
DATASETS = ('train', 'test', 'eval')
EXTRACTORS = ('EAttention', 'SCNN', 'ERNN', 'EAttention_CLS')
AUGMENTATIONS = ('shuffle', 'change_lane', 'flow_scale', 'noise', 'mask')


def _collect(block):
    """Statements of one block -> dict. Rejects repeated rules."""
    values = {}
    for st in block.statements:
        if st.keyword in REPEATABLE:
            key, value = st.value
            group = values.setdefault(st.keyword, {})
            if key in group:
                raise TSLError(f'{st.keyword} {key!r} is given twice', st.line)
            group[key] = value
        else:
            if st.keyword in values:
                raise TSLError(f'{st.keyword!r} is given twice', st.line)
            values[st.keyword] = st.value
    return values


def _resolve(name, blocks, seen=()):
    """Apply 'extends': parent values first, child values override."""
    block = blocks[name]
    if name in seen:
        raise TSLError(f'circular extends: {" -> ".join(seen + (name,))}', block.line)
    own = _collect(block)
    if not block.parent:
        return own
    if block.parent not in blocks:
        raise TSLError(f'{name!r} extends unknown block {block.parent!r}', block.line)
    merged = dict(_resolve(block.parent, blocks, seen + (name,)))
    for key, value in own.items():
        if key in REPEATABLE:
            merged[key] = {**merged.get(key, {}), **value}
        else:
            merged[key] = value
    return merged


def _require(values, required, block):
    missing = [r for r in required if r not in values]
    if missing:
        raise TSLError(f'{block.kind} {block.name!r} is missing: {", ".join(missing)}', block.line)


def _check_scenario(values, block):
    _require(values, REQUIRED_SCENARIO, block)
    edges = values['edges']
    for key in ('edges', 'nets', 'routes'):
        if len(values[key]) != len(set(values[key])):
            raise TSLError(f'{block.name!r}: duplicate entry in {key}', block.line)
    for label, pairs in values['connection'].items():
        for pair in pairs:
            parts = pair.split()
            if len(parts) != 2:
                raise TSLError(f'connection {label}: "{pair}" must be "from_edge to_edge"', block.line)


def _check_files(name, values, block, root):
    folder = os.path.join(root, name)
    wanted = [os.path.join(folder, 'env', values['sumocfg'])]
    wanted += [os.path.join(folder, 'env', n) for n in values['nets']]
    wanted += [os.path.join(folder, 'routes', r) for r in values['routes']]
    for path in wanted:
        if not os.path.isfile(path):
            raise TSLError(f'{name!r}: file not found: {os.path.relpath(path, root)}', block.line)


def _check_training(values, block):
    _require(values, REQUIRED_TRAINING, block)
    for key in ('duration', 'workers', 'timesteps', 'batch_size', 'rollout_steps', 'epochs', 'features'):
        if values[key] <= 0:
            raise TSLError(f'{key} must be greater than 0', block.line)
    if values['learning_rate'][1] <= 0:
        raise TSLError('learning_rate must be greater than 0', block.line)
    if values['batch_size'] > values['rollout_steps'] * values['workers']:
        raise TSLError('batch_size cannot be larger than rollout_steps * workers', block.line)
    if values['extractor'] not in EXTRACTORS:
        raise TSLError(f'unknown extractor {values["extractor"]!r}. Allowed: {", ".join(EXTRACTORS)}', block.line)
    for flag in values.get('augment', {}):
        if flag not in AUGMENTATIONS:
            raise TSLError(f'unknown augmentation {flag!r}. Allowed: {", ".join(AUGMENTATIONS)}', block.line)


def _parse(source, parser):
    if parser == 'hand':
        return parse(source)
    if parser == 'antlr':
        try:
            from .ast_builder import build_ast
        except ImportError as error:
            raise ImportError("the ANTLR parser needs the runtime: pip install antlr4-python3-runtime==4.13.2 "
                              "(or call compile_source(..., parser='hand'))") from error
        return build_ast(source)
    raise ValueError(f"parser must be 'antlr' or 'hand', not {parser!r}")


def compile_source(source: str, dataset_root: str = None, parser: str = 'antlr') -> dict:
    """Requires: source is a str; parser is 'antlr' or 'hand'; dataset_root is None or an existing folder.
    Effects: reads files only when dataset_root is given (it checks that the listed files exist).
    Returns: a dict with 'scenarios', 'datasets', 'trainings' and 'rules'. 'rules' is a tuple of
        frozen Rule objects, checked by check_rules(); the other three are fresh dicts.
    Raises: TSLError for one problem, TSLErrors for several; ValueError if parser is not one of the two names;
        ImportError if parser='antlr' and the ANTLR runtime is not installed."""
    try:
        program = _parse(source, parser)
    except RecursionError:
        raise TSLError('expression is nested too deeply')
    tables = {'scenario': {}, 'training': {}}
    for block in program.blocks:
        if block.name in tables[block.kind]:
            raise TSLError(f'{block.kind} {block.name!r} is defined twice', block.line)
        tables[block.kind][block.name] = block

    scenarios = {}
    for name, block in tables['scenario'].items():
        v = _resolve(name, tables['scenario'])
        _check_scenario(v, block)
        if dataset_root:
            _check_files(name, v, block, dataset_root)
        scenarios[name] = dict(
            tls_id=v['intersection'], sumocfg=v['sumocfg'], nets=v['nets'],
            routes=v['routes'], start_time=v.get('start_time', 0),
            edges=v['edges'], connections=v['connection'])

    datasets = {}
    for ds in program.datasets:
        if ds.name not in DATASETS:
            raise TSLError(f'dataset must be one of {", ".join(DATASETS)}', ds.line)
        if ds.name in datasets:
            raise TSLError(f'dataset {ds.name!r} is defined twice', ds.line)
        for s in ds.scenarios:
            if s not in scenarios:
                raise TSLError(f'dataset {ds.name!r} lists unknown scenario {s!r}', ds.line)
        datasets[ds.name] = {s: scenarios[s] for s in ds.scenarios}

    trainings = {}
    for name, block in tables['training'].items():
        v = _resolve(name, tables['training'])
        _check_training(v, block)
        if v['use'] not in datasets:
            raise TSLError(f'training {name!r} uses undefined dataset {v["use"]!r}', block.line)
        trainings[name] = v

    check_rules(program.rules)
    frozen = program.freeze()
    return dict(scenarios=scenarios, datasets=datasets, trainings=trainings,
                rules=frozen.rules)


def compile_file(path: str, dataset_root: str = None, parser: str = 'antlr') -> dict:
    """Requires: path names a readable UTF-8 text file; the other arguments are as in compile_source.
    Effects: reads the file (and the dataset files when dataset_root is given).
    Returns: what compile_source returns for the file's text.
    Raises: OSError if the file cannot be read; otherwise what compile_source raises."""
    with open(path, encoding='utf-8') as handle:
        return compile_source(handle.read(), dataset_root, parser)
