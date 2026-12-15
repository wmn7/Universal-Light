import pytest

np = pytest.importorskip('numpy')

from tsl import compile_source
from tsl.sumo_agent import CHANGE, KEEP, choose

VALUES = dict(phase_time=20, avg_wait=0, green_occupancy=0, red_occupancy=0,
              ns_occupancy=0, ew_occupancy=0, ns_green=True,
              emergency_on_green=False, emergency_on_red=False)


@pytest.mark.parametrize('action, mode, expected', [
    ('change', 'both', (CHANGE, 'rules')),
    ('keep', 'both', (KEEP, 'rules')),
    ('defer', 'both', (CHANGE, 'model')),
    ('defer', 'rules', (KEEP, 'rules')),
    ('keep', 'ai', (CHANGE, 'model')),
])
def test_who_decides(action, mode, expected):
    rules = compile_source(f'rule a: when ns_green then {action};')['rules']
    assert choose(mode, rules, VALUES, lambda: CHANGE) == expected
