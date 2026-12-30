# tests that the panels of rectangular members form a closed surface that faces outward

import numpy as np
import pytest

from raft.member2pnl import meshRectangularMember, meshRectangularMemberForGDF


MEMBERS = {
    'inclined': (np.array([2.0, 1.0, -30.0]), np.array([12.0, 8.0, -20.0])),
    'horizontal': (np.array([5.0, 0.0, -16.5]), np.array([45.5, 0.0, -16.5])),
    'vertical': (np.array([0.0, 3.0, -20.0]), np.array([0.0, 3.0, -5.0])),
}


@pytest.mark.parametrize('rA, rB', MEMBERS.values(), ids=MEMBERS.keys())
@pytest.mark.parametrize('gdf', [False, True])
def test_closed_and_outward(rA, rB, gdf):
    L = np.linalg.norm(rB - rA)
    stations, widths, heights = [0, 0.4*L, L], [12.0, 7.0, 7.0], [6.0, 7.0, 7.0]
    if gdf:
        panels = meshRectangularMemberForGDF(stations, widths, heights, rA, rB, dz_max=3, dw_max=2.5, dh_max=2).reshape(-1, 4, 3)
    else:
        nodes, ids = meshRectangularMember(stations, widths, heights, rA, rB, dz_max=3, dw_max=2.5, dh_max=2, savedNodes=[], savedPanels=[])
        panels = np.array([[nodes[i - 1] for i in p[2:]] for p in ids])

    area = 0.5*np.cross(panels[:, 2] - panels[:, 0], panels[:, 3] - panels[:, 1])
    center = panels.mean(axis=1)

    # no panel is there twice
    assert len(np.unique(center.round(3), axis=0)) == len(center)

    # the area vectors of a closed surface add up to zero, and its volume is positive if they point outward
    np.testing.assert_allclose(area.sum(axis=0), 0, atol=1e-2*np.linalg.norm(area, axis=1).sum())
    first = 0.4*L*(2*12*6 + 2*7*7 + 12*7 + 7*6)/6
    np.testing.assert_allclose(np.sum(center*area)/3, first + 0.6*L*49, rtol=1e-2)

    # it is where the member is
    assert np.all(np.linalg.norm(center - 0.5*(rA + rB), axis=1) < 0.5*L + 10)
