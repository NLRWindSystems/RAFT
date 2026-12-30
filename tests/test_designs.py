# Tests that the designs in the "designs" folder can be used

import os

import pytest
import yaml

import raft

designs_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'designs')
list_files = [os.path.join(designs_dir, name) for name in ['OC3spar.yaml', 'OC4semi.yaml', 'VolturnUS-S.yaml']]


def load(file):
    with open(file) as f:
        return yaml.load(f, Loader=yaml.FullLoader)


@pytest.mark.parametrize('file', list_files, ids=os.path.basename)
def test_load_design(file):
    model = raft.Model(load(file))
    assert len(model.fowtList) == 1


@pytest.mark.parametrize('file', list_files, ids=os.path.basename)
def test_water_depth(file):
    design = load(file)
    assert design['site']['water_depth'] == design['mooring']['water_depth']
