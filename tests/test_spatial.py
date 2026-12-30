"""unit tests for kalma.spatial."""

import numpy as np

from kalma.spatial import KDTree, OccupancyGrid2D, RingBuffer, VoxelGrid, WeightedGraph


def test_kdtree_matches_brute_force(rng: np.random.Generator) -> None:
    pts = rng.uniform(-10.0, 10.0, size=(200, 3))
    tree = KDTree(pts)

    for _ in range(15):
        q = rng.uniform(-10.0, 10.0, size=3)
        bf_d = np.linalg.norm(pts - q, axis=1)
        bf_order = np.argsort(bf_d)

        dists, idxs = tree.query(q, k=5)
        assert np.allclose(dists, bf_d[bf_order[:5]], atol=1e-12)
        assert np.array_equal(idxs, bf_order[:5])

        r = 3.5
        r_dists, r_idxs = tree.query_radius(q, r)
        bf_mask = bf_d <= r
        bf_r_order = np.argsort(bf_d[bf_mask])
        bf_r_idx = np.nonzero(bf_mask)[0][bf_r_order]
        assert np.allclose(r_dists, bf_d[bf_r_idx], atol=1e-12)
        assert np.array_equal(r_idxs, bf_r_idx)


def test_voxel_and_occupancy_grids(rng: np.random.Generator) -> None:
    pts = rng.uniform(0.0, 1.0, size=(150, 3))
    vg = VoxelGrid(voxel_size=0.25)
    vg.insert_points(pts)
    assert vg.is_occupied(pts[0])
    assert not vg.is_occupied([5.0, 5.0, 5.0])
    ds = vg.downsample(pts)
    assert 0 < ds.shape[0] <= 64
    assert np.all(ds >= 0.0) and np.all(ds <= 1.0)

    occ = OccupancyGrid2D(resolution=0.1, origin=(0.0, 0.0), shape=(20, 20))
    for _ in range(3):
        occ.update_ray([0.05, 0.05], [1.05, 0.05], hit=True)
    prob = occ.probability_grid()
    assert prob[0, 5] < 0.25
    assert prob[0, 10] > 0.85


def test_ring_buffer_and_weighted_graph() -> None:
    rb: RingBuffer[int] = RingBuffer(3)
    assert len(rb) == 0 and not rb.is_full
    rb.push(1)
    rb.push(2)
    rb.push(3)
    assert rb.is_full and rb.to_list() == [1, 2, 3]
    rb.push(4)
    assert rb.to_list() == [2, 3, 4]

    g: WeightedGraph[str] = WeightedGraph(directed=False)
    g.add_edge("a", "b", 2.5)
    assert ("b", 2.5) in g.neighbors("a")
    assert ("a", 2.5) in g.neighbors("b")
    assert set(g.nodes()) == {"a", "b"}
