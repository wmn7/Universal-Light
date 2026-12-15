"""Run with:  python -m pytest tsl"""
import os

import pytest

from sumo_datasets.EVAL_CONFIG import EVAL_SUMO_CONFIG
from sumo_datasets.TEST_CONFIG import TEST_SUMO_CONFIG
from sumo_datasets.TRAIN_CONFIG import TRAIN_SUMO_CONFIG
from tsl import TSLError, compile_file, compile_source

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'sumo_datasets')
EXAMPLE = os.path.join(HERE, 'examples', 'unitsa.tsl')


@pytest.fixture(scope='module')
def result():
    return compile_file(EXAMPLE, DATA)


@pytest.mark.parametrize('name, original', [
    ('train', TRAIN_SUMO_CONFIG), ('test', TEST_SUMO_CONFIG), ('eval', EVAL_SUMO_CONFIG)])
def test_same_data_as_original_python_config(result, name, original):
    assert result['datasets'][name] == original


def test_baseline_matches_train_script(result):
    t = result['trainings']['baseline']
    assert (t['workers'], t['batch_size'], t['rollout_steps'], t['epochs']) == (12, 128, 500, 5)
    assert t['learning_rate'] == ('linear', 1e-3)


def test_extends_overrides_without_changing_parent(result):
    assert result['trainings']['no_augmentation']['augment'] == {'shuffle': False, 'flow_scale': False}
    assert result['trainings']['baseline']['augment'] == {'shuffle': True, 'flow_scale': True}


GOOD = open(EXAMPLE).read()


@pytest.mark.parametrize('old, new, message', [
    ('workers 12', 'workerz 12', 'unknown rule'),
    ('workers 12', 'workers 12\n workers 3', 'given twice'),
    ('workers 12', 'workers 0', 'greater than 0'),
    ('workers 12', 'workers 1.5', 'whole number'),
    ('batch_size 128', 'batch_size 999999', 'cannot be larger'),
    ('extractor EAttention', 'extractor Magic', 'unknown extractor'),
    ('augment shuffle on', 'augment spin on', 'unknown augmentation'),
    ('augment shuffle on', 'augment shuffle yes', "'on' or 'off'"),
    ('linear(1e-3)', 'cosine(1e-3)', 'linear'),
    ('use train', 'use nothing', 'undefined dataset'),
    ('routes 0..4', 'routes 4..0', 'backwards'),
    ('routes 0..4', 'routes 0..9', 'file not found'),
    ('"E0 E1", "-E1', '"E0", "-E1', 'from_edge to_edge'),
    ('extends train_four_3 {', 'extends ghost {', 'unknown block'),
    ('dataset eval  = test_four_34', 'dataset eval = ghost', 'unknown scenario'),
    ('    intersection J1\n', '', 'missing'),
    ('workers 12', 'workers 12 @', 'unexpected character'),
])
def test_bad_input_is_rejected_with_a_clear_message(old, new, message):
    assert old in GOOD
    with pytest.raises(TSLError, match=message):
        compile_source(GOOD.replace(old, new, 1), DATA)


def test_error_reports_line_number():
    with pytest.raises(TSLError, match='line 2'):
        compile_source('# comment\nbanana')


def test_circular_extends():
    with pytest.raises(TSLError, match='circular'):
        compile_source('scenario a extends b {}\nscenario b extends a {}')
