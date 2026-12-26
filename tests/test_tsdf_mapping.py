"""Tests for pyroffi.mapping (TSDF fusion, TSDF -> ESDF, decay, labels, read-outs).

Independent oracles, sharing no code with the module under test:
  - Depth images come from sphere tracing analytic scene SDFs (``_render``).
  - Ground truth is the analytic SDF at voxel centres.
  - The ESDF pipeline is checked against scipy's KDTree nearest-seed distance,
    with seeds re-derived in numpy from the fused TSDF using cuRobo V2's rule.

edt_solver="pba" needs a CUDA JAX device and _pba_cuda_lib.so; without them
the module runs with edt_solver="jfa" on the shared-grid tests and skips the
PBA-specific ones (matching tests/test_esdf.py).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import jaxlie
import numpy as np
import pytest
from scipy.spatial import KDTree

from pyroffi.collision import esdf_query_jax
from pyroffi.mapping import (
    DepthObservation,
    TSDFConfig,
    TSDFMapper,
    box_sdf,
    sphere_sdf,
)
from pyroffi.mapping import _esdf, _extract
from pyroffi.mapping import _storage as st

_PBA_LIB = (
    Path(__file__).resolve().parents[1]
    / "src/pyroffi/cuda_kernels/esdf/_pba_cuda_lib.so"
)
HAS_PBA = jax.default_backend() == "gpu" and _PBA_LIB.exists()
EDT: Literal["pba", "jfa"] = "pba" if HAS_PBA else "jfa"

VS = 0.01
TRUNC = 0.04
GRID_SHAPE = (60, 60, 30)
ORIGIN = (-0.3, -0.3, -0.05)
K = jnp.array([[150.0, 0, 80], [0, 150.0, 60], [0, 0, 1]], jnp.float32)
HW = (120, 160)
EYES = [(0.6, 0.0, 0.5), (-0.3, 0.5, 0.5), (-0.3, -0.5, 0.5)]

BOX = box_sdf((0.0, 0.0, 0.05), (0.12, 0.08, 0.05))
SPHERE_C = (0.1, 0.1, 0.08)
SPHERE = sphere_sdf(SPHERE_C, 0.06)


def scene_sdf(p):
    return jnp.minimum(BOX(p), SPHERE(p))


def _look_at(eye, target=(0.0, 0.0, 0.05)):
    eye = np.asarray(eye, float)
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    rot = np.stack([x, np.cross(z, x), z], axis=1)  # OpenCV: x right, y down, z fwd
    return jaxlie.SE3.from_rotation_and_translation(
        jaxlie.SO3.from_matrix(rot), eye
    ).wxyz_xyz


def _rays(T):
    h, w = HW
    v, u = jnp.meshgrid(jnp.arange(h), jnp.arange(w), indexing="ij")
    ray = jnp.stack(
        [
            (u + 0.5 - K[0, 2]) / K[0, 0],
            (v + 0.5 - K[1, 2]) / K[1, 1],
            jnp.ones((h, w)),
        ],
        -1,
    ).reshape(-1, 3)
    se3 = jaxlie.SE3(T)
    return se3.translation(), se3.rotation() @ ray


def _render(T, sdf, steps=400):
    """Camera-z depth of an analytic SDF by sphere tracing (0 = miss)."""
    o, d = _rays(T)
    scale = jnp.linalg.norm(d, axis=-1)

    def body(_, t):
        s = sdf(o + d * t[:, None])
        return t + jnp.where(s > 1e-4, s, 0.0) / scale

    t = jax.lax.fori_loop(0, steps, body, jnp.full(d.shape[0], 0.05))
    hit = jnp.abs(sdf(o + d * t[:, None])) < 1e-3
    return jnp.where(hit, t, 0.0).reshape(HW), (o + d * t[:, None]).reshape(*HW, 3)


def _observation(sdf=scene_sdf, eyes=EYES, labels=False, valid=None):
    Ts = jnp.stack([jnp.asarray(_look_at(e)) for e in eyes])
    depth, lab = [], []
    for T in Ts:
        d, p = _render(T, sdf)
        depth.append(d)
        lab.append(jnp.where(SPHERE(p) < BOX(p), 1, 0).astype(jnp.int32))
    depth = jnp.stack(depth)
    return DepthObservation(
        depth=depth,
        intrinsics=jnp.stack([K] * len(eyes)),
        world_T_camera=Ts,
        labels=jnp.stack(lab) if labels else None,
        valid=valid(depth, jnp.stack(lab)) if valid else None,
    )


def _cfg(**kw) -> TSDFConfig:
    base = TSDFConfig(
        grid_shape=GRID_SHAPE,
        origin=ORIGIN,
        voxel_size=VS,
        truncation_distance=TRUNC,
        edt_solver=EDT,
    )
    return dataclasses.replace(base, **kw)


def _grid_ijk(cfg):
    ii = np.stack(
        np.meshgrid(*(np.arange(n) for n in cfg.grid_shape), indexing="ij"), -1
    )
    return ii


def _dump(mapper, state):
    """Combined SDF of every grid voxel as numpy (SDF_INF where unknown)."""
    cfg = mapper.config
    ijk = jnp.asarray(_grid_ijk(cfg))
    return np.asarray(st.sample_voxels(cfg, state, ijk))


def _truth(cfg, sdf=scene_sdf):
    pts = np.asarray(cfg.origin) + _grid_ijk(cfg) * cfg.voxel_size
    return np.asarray(sdf(jnp.asarray(pts, jnp.float32)))


@pytest.fixture(scope="module")
def obs():
    return _observation()


@pytest.fixture(scope="module")
def fused(obs):
    """(mapper, state) for dense and sparse storage of the same frame."""
    out = {}
    for storage in ("dense", "sparse"):
        kw = {"max_blocks": 400} if storage == "sparse" else {}
        m = TSDFMapper(_cfg(storage=storage, **kw))
        out[storage] = (m, m.integrate(m.init(), obs))
    return out


# --- fusion -------------------------------------------------------------------


def test_dense_and_sparse_agree(fused):
    (md, sd), (ms, ss) = fused["dense"], fused["sparse"]
    np.testing.assert_array_equal(_dump(md, sd), _dump(ms, ss))
    np.testing.assert_array_equal(
        np.asarray(md.compute_esdf(sd).grid), np.asarray(ms.compute_esdf(ss).grid)
    )
    assert int(ss.allocation_failures) == 0
    # Sparse storage only holds blocks near the observed surface.
    assert int(ss.num_allocated) < 0.5 * md.config.num_blocks


def test_fused_sdf_matches_scene_near_surface(fused):
    m, s = fused["dense"]
    got, true = _dump(m, s), _truth(m.config)
    near = (got < 1e9) & (np.abs(true) < 0.02)
    assert near.sum() > 3000
    # Projective TSDF distance is measured along the ray, so away from the
    # surface it overestimates |sdf| at grazing angles. What it must get
    # right is the sign, and a zero crossing at the true surface.
    # Sign errors only go the safe way: a free voxel beside a silhouette edge
    # projects onto the object in another view and fuses negative (cuRobo V2
    # does the same). An occupied voxel never fuses as free.
    off = near & (np.abs(true) > 0.6 * VS)
    false_free = off & (true < 0) & (got > 0)
    false_occupied = off & (true > 0) & (got < 0)
    assert false_free.sum() == 0
    assert false_occupied.sum() < 0.1 * off.sum()
    on = (got < 1e9) & (np.abs(true) < 0.5 * VS)
    assert np.median(np.abs(got[on])) < 0.6 * VS
    # Values are truncated.
    assert got[got < 1e9].max() <= TRUNC + 1e-6
    assert got[got < 1e9].min() >= -TRUNC - 1e-6


def test_unseen_voxels_stay_unknown(fused):
    m, s = fused["dense"]
    got, true = _dump(m, s), _truth(m.config)
    deep = true < -(TRUNC + 2 * VS)  # behind the truncation band
    assert (got[deep] > 1e9).all()


# --- TSDF -> ESDF -----------------------------------------------------------------


def _np_seeds(cfg, tsdf):
    known = tsdf < 1e9
    return known & ((np.abs(tsdf) <= 0.9 * VS) | (tsdf < -(TRUNC - 1.1 * VS)))


@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_esdf_matches_brute_force_from_scatter_seeds(fused, storage):
    m0, s = fused[storage]
    m = TSDFMapper(
        _cfg(
            storage=storage,
            seeding_method="scatter",
            adjacent_skip_steps=0.0,
            **({"max_blocks": 400} if storage == "sparse" else {}),
        )
    )
    tsdf = _dump(m, s)
    seeds = _np_seeds(m.config, tsdf)
    ijk = _grid_ijk(m.config)
    dist, _ = KDTree(ijk[seeds]).query(ijk.reshape(-1, 3))
    dist = dist.reshape(seeds.shape) * VS
    expect = np.where(tsdf < 0, -dist, dist)
    got = np.asarray(m.compute_esdf(s).grid)
    if EDT == "pba":
        np.testing.assert_allclose(got, expect, atol=1e-5)
    else:  # JFA is approximate
        assert np.mean(np.abs(got - expect) < 1e-5) > 0.99


def test_gather_seeds_dilate_scatter_seeds(fused):
    m, s = fused["dense"]
    cfg = m.config
    scatter = np.asarray(_esdf.seed_mask(_cfg(seeding_method="scatter"), s))
    gather = np.asarray(_esdf.seed_mask(cfg, s))
    assert scatter.sum() > 500
    assert (gather | ~scatter).all()
    assert gather.sum() > scatter.sum()


def test_esdf_tracks_scene_distance(fused):
    m, s = fused["dense"]
    esdf = m.compute_esdf(s)
    g, true = np.asarray(esdf.grid), _truth(m.config)
    free = (true > 0.02) & (true < 0.1) & (g < 1e3)
    assert free.sum() > 10_000
    assert np.median(np.abs(g[free] - true[free])) < 1.5 * VS
    # The observed outer shell (within the truncation band) is never positive.
    shell = (_dump(m, s) < -0.9 * VS) & (true < 0)
    assert shell.sum() > 200
    assert (g[shell] <= 0.0).all()
    # Queries through the public collision API agree with the grid.
    pts = jnp.asarray(
        np.asarray(m.config.origin) + _grid_ijk(m.config)[::7, ::7, ::5] * VS
    )
    q = np.asarray(esdf_query_jax(pts, esdf.grid, esdf.origin, esdf.voxel_size))
    np.testing.assert_allclose(q, g[::7, ::7, ::5], atol=1e-5)


def test_coarse_esdf_grid(fused):
    _, s = fused["dense"]
    m = TSDFMapper(
        _cfg(
            esdf_grid_shape=(30, 30, 15),
            esdf_origin=(-0.29, -0.29, -0.04),
            esdf_voxel_size=0.02,
        )
    )
    esdf = m.compute_esdf(s)
    assert esdf.grid.shape == (30, 30, 15)
    ijk = _grid_ijk(
        TSDFConfig(
            grid_shape=(30, 30, 15), origin=(-0.29, -0.29, -0.04), voxel_size=0.02
        )
    )
    pts = np.asarray(esdf.origin) + ijk * 0.02
    true = np.asarray(scene_sdf(jnp.asarray(pts, jnp.float32)))
    g = np.asarray(esdf.grid)
    free = (true > 0.04) & (true < 0.12) & (g < 1e3)
    assert free.sum() > 1000
    assert np.median(np.abs(g[free] - true[free])) < 0.03


# --- decay, reset, clear, static ----------------------------------------------------


def test_decay_removes_departed_object():
    for storage in ("dense", "sparse"):
        kw = {"max_blocks": 400} if storage == "sparse" else {}
        m = TSDFMapper(_cfg(storage=storage, frustum_decay=0.3, **kw))
        s = m.integrate(m.init(), _observation())
        before = int(s.num_allocated)
        assert _sphere_only_points(m, s) > 50
        without = _observation(sdf=BOX)
        for _ in range(12):
            s = m.integrate(s, without)
        assert _sphere_only_points(m, s) == 0
        # The box is re-observed every frame and survives.
        assert _box_only_points(m, s) > 50
        if storage == "sparse":
            assert int(s.num_allocated) < before


def _surface_near(m, s, center, radius, label_keep=None):
    pts, n = m.surface_points(s, 50_000, label_keep=label_keep)
    pts = np.asarray(pts[: int(n)])
    return int((np.linalg.norm(pts - np.asarray(center), axis=-1) < radius).sum())


def _box_only_points(m, s, label_keep=None):
    pts, n = m.surface_points(s, 50_000, label_keep=label_keep)
    p = jnp.asarray(pts[: int(n)])
    return int(((jnp.abs(BOX(p)) < 0.01) & (SPHERE(p) > 0.04)).sum())


def _sphere_only_points(m, s, label_keep=None):
    """Surface points on the sphere's far side from the box (the two are ~2 cm apart)."""
    pts, n = m.surface_points(s, 50_000, label_keep=label_keep)
    p = jnp.asarray(pts[: int(n)])
    return int(((SPHERE(p) < 0.02) & (BOX(p) > 0.04)).sum())


def test_static_stamp_survives_reset_and_decay():
    table = box_sdf((0.0, 0.0, -0.02), (0.25, 0.25, 0.02))
    for storage in ("dense", "sparse"):
        m = TSDFMapper(_cfg(storage=storage, frustum_decay=0.3))
        s = m.stamp_static(m.init(), table)
        esdf = m.compute_esdf(s)
        # With no depth at all, the stamped table is an obstacle.
        q = lambda e, p: float(
            esdf_query_jax(jnp.asarray(p), e.grid, e.origin, e.voxel_size)
        )  # noqa: E731
        assert q(esdf, [0.0, 0.0, -0.02]) <= 0.0
        assert abs(q(esdf, [0.0, 0.0, 0.03]) - 0.03) < 1.5 * VS
        s = m.integrate(s, _observation())
        for _ in range(5):
            s = m.integrate(s, _observation(sdf=lambda p: jnp.full(p.shape[:-1], 1.0)))
        s = m.reset(s)
        assert int(s.frame) == 0
        got = _dump(m, s)
        assert (
            got[got < 1e9]
            == np.asarray(
                st.sample_voxels(
                    m.config, s, jnp.asarray(_grid_ijk(m.config)), static_only=True
                )
            )[got < 1e9]
        ).all()
        assert q(m.compute_esdf(s), [0.0, 0.0, -0.02]) <= 0.0
        # Dynamic content is gone after reset.
        assert _sphere_only_points(m, s) == 0
        # keep_static=False wipes everything.
        assert (_dump(m, m.reset(s, keep_static=False)) > 1e9).all()


def test_clear_region(fused):
    m, s = fused["sparse"]
    lo = np.asarray(SPHERE_C) - 0.1
    s2 = m.clear_region(s, lo, lo + 0.2)
    assert _surface_near(m, s, SPHERE_C, 0.07) > 50
    assert _surface_near(m, s2, SPHERE_C, 0.07) == 0
    assert _surface_near(m, s2, (-0.1, -0.05, 0.05), 0.04) > 10


# --- masks and labels -------------------------------------------------------------


def test_valid_mask_drops_pixels():
    m = TSDFMapper(_cfg())
    o = _observation(valid=lambda depth, lab: lab == 0)
    s = m.integrate(m.init(), o)
    assert _sphere_only_points(m, s) == 0
    assert _surface_near(m, s, (0.0, -0.05, 0.1), 0.05) > 50


def test_label_filter_is_runtime_and_excludes_class():
    m = TSDFMapper(_cfg(num_labels=2))
    s = m.integrate(m.init(), _observation(labels=True))
    full = np.asarray(m.compute_esdf(s).grid)
    no_sphere = np.asarray(m.compute_esdf(s, label_keep=[True, False]).grid)
    no_box = np.asarray(m.compute_esdf(s, label_keep=[False, True]).grid)
    q = (
        np.asarray(SPHERE_C) + np.array([0.04, 0.04, 0.0]) / np.sqrt(2) * 1.4
    )  # ~2cm outside sphere
    idx = tuple(np.round((q - np.asarray(ORIGIN)) / VS).astype(int))
    assert full[idx] < 0.04
    assert no_sphere[idx] > full[idx] + 0.02
    assert abs(no_box[idx] - full[idx]) < 1.5 * VS
    # Mesh / points honour the same filter.
    assert _sphere_only_points(m, s, label_keep=[True, False]) == 0
    assert _sphere_only_points(m, s, label_keep=[False, True]) > 50
    assert _surface_near(m, s, (0.0, -0.05, 0.1), 0.05, label_keep=[False, True]) == 0


def test_labels_require_num_labels(obs):
    m = TSDFMapper(_cfg())
    with pytest.raises(ValueError):
        m.integrate(m.init(), _observation(labels=True))


# --- sparse capacity -------------------------------------------------------------


def test_sparse_pool_overflow_is_counted(obs):
    m = TSDFMapper(_cfg(storage="sparse", max_blocks=10))
    s = m.integrate(m.init(), obs)
    assert int(s.num_allocated) == 10
    assert int(s.allocation_failures) > 0
    assert np.isfinite(np.asarray(m.compute_esdf(s).grid)).all()


# --- read-outs ---------------------------------------------------------------------


def test_mesh_lies_on_surface_and_faces_out(fused):
    m, s = fused["sparse"]
    tri, n = m.extract_mesh(s, 100_000)
    n = int(n)
    assert 1000 < n < 100_000
    tri = np.asarray(tri[:n])
    centroid = tri.mean(1)
    sd = np.asarray(scene_sdf(jnp.asarray(centroid)))
    assert np.median(np.abs(sd)) < 0.5 * VS
    # Normals point up the TSDF's own gradient (into free space). The analytic
    # scene is the wrong reference here: the TSDF also has real zero crossings
    # at silhouette fattening, which the scene does not.
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    tsdf = lambda p: _extract.sample_trilinear(m.config, s, p[None])[0]  # noqa: E731
    grad = np.asarray(jax.vmap(jax.grad(tsdf))(jnp.asarray(centroid)))
    agree = (normal * grad).sum(-1) > 0
    assert agree.mean() > 0.99


def test_mesh_capacity_is_respected(fused):
    m, s = fused["dense"]
    tri, n = m.extract_mesh(s, 100)
    assert tri.shape == (100, 3, 3) and int(n) == 100


def test_raycast_reproduces_input_depth(fused, obs):
    m, s = fused["sparse"]
    depth, hit = m.raycast_depth(s, K, obs.world_T_camera[0], HW)
    d_in = np.asarray(obs.depth[0])
    both = np.asarray(hit) & (d_in > 0)
    assert both.sum() > 0.85 * (d_in > 0).sum()
    assert np.mean(np.abs(np.asarray(depth)[both] - d_in[both])) < 0.5 * VS
    # Nothing is hit where the camera saw nothing.
    assert np.asarray(hit)[d_in == 0].mean() < 0.02


def test_surface_points_are_near_surface(fused):
    m, s = fused["dense"]
    pts, n = m.surface_points(s, 50_000)
    pts = np.asarray(pts[: int(n)])
    assert len(pts) > 1000
    assert np.median(np.abs(np.asarray(scene_sdf(jnp.asarray(pts))))) < VS


def test_config_validation():
    with pytest.raises(ValueError):
        _cfg(block_size=3)
    with pytest.raises(ValueError):
        _cfg(max_blocks=10)  # dense
    with pytest.raises(ValueError):
        _cfg(esdf_grid_shape=(2000, 10, 10))
