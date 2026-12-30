"""unit tests for kalma.spatial."""

import numpy as np

from kalma.spatial import KDTree, OccupancyGrid2D, Octree, RingBuffer, VoxelGrid, WeightedGraph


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


def test_octree_box_and_sphere_queries_match_brute_force(rng: np.random.Generator) -> None:
    pts = rng.uniform(-5.0, 5.0, size=(250, 3))
    tree = Octree(center=[0.0, 0.0, 0.0], half_size=5.5, capacity=6, max_depth=6)
    for pt in pts:
        assert tree.insert(pt)
    assert len(tree) == 250
    assert not tree.insert([10.0, 0.0, 0.0])

    box_c = np.array([1.0, -0.5, 0.8])
    box_h = 1.6
    got_box = tree.query_box(box_c, box_h)
    exp_box = pts[np.all(np.abs(pts - box_c) <= box_h, axis=1)]
    assert got_box.shape == exp_box.shape
    got_sorted = got_box[np.lexsort(got_box.T)]
    exp_sorted = exp_box[np.lexsort(exp_box.T)]
    assert np.allclose(got_sorted, exp_sorted, atol=1e-12)

    sph_c = np.array([-1.2, 0.9, -0.4])
    sph_r = 2.1
    got_sph = tree.query_sphere(sph_c, sph_r)
    exp_sph = pts[np.linalg.norm(pts - sph_c, axis=1) <= sph_r]
    assert got_sph.shape == exp_sph.shape
    got_s_sorted = got_sph[np.lexsort(got_sph.T)]
    exp_s_sorted = exp_sph[np.lexsort(exp_sph.T)]
    assert np.allclose(got_s_sorted, exp_s_sorted, atol=1e-12)
