import numpy as np
import pytest

from experiments.pt_orp01.amodal_complete import exclusive_instances, inspect_field


@pytest.mark.parametrize("parallel_id", [3, 2])
def test_crossing_gap_excludes_touching_parallel_neighbor(parallel_id):
    labels = np.zeros((108, 82), dtype=np.uint16)
    for y in range(5, 96):
        # The lower focal segment bends alongside the parallel neighbor.
        x = 19 + max(0, y - 63) // 2
        labels[y, x : x + 12] = 1
        if 15 <= y < 84:
            labels[y, x + 12 : x + 19] = parallel_id
    labels[23:30, 4:45] = 2
    if parallel_id == 3:
        # One fringe ray grazes the separate parallel neighbor.
        labels[27, 30] = 3

    drafts, records = inspect_field(labels, exclusive_instances(labels), "synthetic")
    a, b, c, d = drafts[1].bbox
    recovered = np.zeros_like(labels, dtype=bool)
    recovered[a:c, b:d] = drafts[1].mask & (labels[a:c, b:d] != 1)
    gap_support = np.zeros_like(recovered)
    gap_support[23:30, 19:31] = True

    assert records[0]["bridged_gaps"] == 1
    assert records[0]["added_under_neighbor_ids"] == [2]
    assert recovered.sum() >= 0.70 * gap_support.sum()
    assert not np.any(recovered & (labels == 3))
    assert np.all(gap_support[recovered])
    assert np.all(labels[recovered] == 2)


def test_bridge_can_require_two_consecutive_occluder_ids():
    labels = np.zeros((40, 44), dtype=np.uint16)
    labels[14:20, 2:15] = 1
    labels[14:20, 23:40] = 1
    labels[2:36, 15:19] = 2
    labels[2:36, 19:23] = 3

    _, records = inspect_field(labels, exclusive_instances(labels), "synthetic")
    assert records[0]["added_overlap_area"] == 48
    assert records[0]["added_under_neighbor_ids"] == [2, 3]
