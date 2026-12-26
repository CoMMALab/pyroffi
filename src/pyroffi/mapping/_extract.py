"""Read-outs of a TSDF map: surface mesh, rendered depth, surface points.

* :func:`extract_mesh` uses marching tetrahedra (each voxel cube split into 6
  tetrahedra around its main diagonal). cuRobo V2 uses marching cubes; this
  version needs no 256-case table (its 16-case table is derived below) and
  gives a crack-free surface with more triangles.
* :func:`raycast_depth` sphere-traces the trilinear TSDF from a pinhole
  camera (cuRobo V2 ``builder_raycast``).
* :func:`surface_points` returns the centres of surface voxels: a point cloud
  for prrax's roboGPU checker.

All outputs are fixed-capacity arrays with a valid count, so they jit.
"""

from __future__ import annotations

import itertools
from typing import Optional

import jax
import jax.numpy as jnp
import jaxlie
import numpy as np

from . import _storage as st
from ._types import SDF_UNKNOWN, TSDFConfig, TSDFState

# Cube corner c has offset (c & 1, (c >> 1) & 1, (c >> 2) & 1).
_CORNERS = np.array([[c & 1, (c >> 1) & 1, (c >> 2) & 1] for c in range(8)], np.int32)
# Kuhn split: 6 tetrahedra 0 -> e_a -> e_a + e_b -> 7 for every axis order.
_TETS = np.array(
    [
        [0, 1 << a, (1 << a) | (1 << b), 7]
        for a, b, _ in itertools.permutations(range(3))
    ],
    np.int32,
)
_TET_EDGES = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], np.int32)


def _edge_index(i: int, j: int) -> int:
    return [tuple(e) for e in _TET_EDGES.tolist()].index(tuple(sorted((i, j))))


def _build_case_table() -> tuple[np.ndarray, np.ndarray]:
    """For each of the 16 inside/outside patterns of a tetrahedron, up to two
    triangles as triples of edge indices. Orientation is fixed later."""
    tris = np.zeros((16, 2, 3), np.int32)
    valid = np.zeros((16, 2), bool)
    for case in range(16):
        inside = [v for v in range(4) if case >> v & 1]
        outside = [v for v in range(4) if not case >> v & 1]
        if len(inside) in (1, 3):
            odd = inside[0] if len(inside) == 1 else outside[0]
            others = [v for v in range(4) if v != odd]
            tris[case, 0] = [_edge_index(odd, o) for o in others]
            valid[case, 0] = True
        elif len(inside) == 2:
            (a, b), (c, d) = inside, outside
            ac, ad, bd, bc = (_edge_index(*e) for e in ((a, c), (a, d), (b, d), (b, c)))
            tris[case, 0] = [ac, ad, bd]
            tris[case, 1] = [ac, bd, bc]
            valid[case] = True
    return tris, valid


_CASE_TRIS, _CASE_VALID = _build_case_table()


def extract_mesh(
    cfg: TSDFConfig,
    state: TSDFState,
    max_triangles: int,
    label_keep: Optional[jax.Array] = None,
    keep_unlabeled: jax.Array | bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Zero level set of the combined TSDF.

    Returns ``triangles`` float32 [max_triangles, 3, 3] (counter-clockwise
    seen from outside, so normals point into free space) and ``count``, the
    number of valid leading rows. A cube is meshed only if all 8 corners are
    observed. If the surface needs more than ``max_triangles``, the excess is
    dropped and ``count == max_triangles``.
    """
    ijk, live = st.pool_voxel_ijk(cfg, state)
    ijk, live = ijk.reshape(-1, 3), live.reshape(-1)
    corner_ijk = ijk[:, None, :] + jnp.asarray(_CORNERS)[None]  # [N, 8, 3]
    vals = st.sample_voxels(
        cfg, state, corner_ijk, label_keep=label_keep, keep_unlabeled=keep_unlabeled
    )  # [N, 8]
    known = jnp.all(vals < SDF_UNKNOWN, axis=-1)
    crosses = (vals.min(-1) < 0.0) & (vals.max(-1) >= 0.0)
    max_cubes = max(1, max_triangles // 2)
    (cube,) = jnp.nonzero(live & known & crosses, size=max_cubes, fill_value=-1)
    cube_ok = cube >= 0
    cube = jnp.maximum(cube, 0)

    pos = st.voxel_centers(cfg, corner_ijk[cube])  # [M, 8, 3]
    v = vals[cube]  # [M, 8]
    tet_pos = pos[:, _TETS]  # [M, 6, 4, 3]
    tet_v = v[:, _TETS]  # [M, 6, 4]
    inside = tet_v < 0.0
    case = (inside * jnp.array([1, 2, 4, 8])).sum(-1)  # [M, 6]

    e0, e1 = _TET_EDGES[:, 0], _TET_EDGES[:, 1]
    va, vb = tet_v[..., e0], tet_v[..., e1]  # [M, 6, 6]
    denom = va - vb
    t = jnp.where(jnp.abs(denom) > 1e-12, va / jnp.where(denom == 0, 1.0, denom), 0.5)
    t = jnp.clip(t, 0.0, 1.0)
    edge_pts = tet_pos[..., e0, :] + t[..., None] * (
        tet_pos[..., e1, :] - tet_pos[..., e0, :]
    )

    tri_e = jnp.asarray(_CASE_TRIS)[case]  # [M, 6, 2, 3]
    tri_ok = jnp.asarray(_CASE_VALID)[case] & cube_ok[:, None, None]
    m_idx = jnp.arange(tri_e.shape[0])[:, None, None, None]
    t_idx = jnp.arange(6)[None, :, None, None]
    tri = edge_pts[m_idx, t_idx, tri_e]  # [M, 6, 2, 3, 3]

    # Orient: normal must point from the inside vertices toward the outside ones.
    n_in = inside.sum(-1, keepdims=True).clip(1)
    n_out = (~inside).sum(-1, keepdims=True).clip(1)
    c_in = (tet_pos * inside[..., None]).sum(-2) / n_in
    c_out = (tet_pos * (~inside)[..., None]).sum(-2) / n_out
    outward = (c_out - c_in)[:, :, None, :]
    normal = jnp.cross(tri[..., 1, :] - tri[..., 0, :], tri[..., 2, :] - tri[..., 0, :])
    flip = (normal * outward).sum(-1) < 0.0
    tri = jnp.where(flip[..., None, None], tri[..., [0, 2, 1], :], tri)

    tri = tri.reshape(-1, 3, 3)
    tri_ok = tri_ok.reshape(-1)
    (idx,) = jnp.nonzero(tri_ok, size=max_triangles, fill_value=-1)
    out = jnp.where((idx >= 0)[:, None, None], tri[jnp.maximum(idx, 0)], 0.0)
    count = jnp.minimum(tri_ok.sum(), max_triangles)
    return out, count


def sample_trilinear(
    cfg: TSDFConfig,
    state: TSDFState,
    points: jax.Array,
    label_keep: Optional[jax.Array] = None,
    keep_unlabeled: jax.Array | bool = True,
) -> jax.Array:
    """Trilinear combined SDF at world points; unknown (>= SDF_UNKNOWN) if any
    of the 8 surrounding voxels is unobserved."""
    origin = jnp.asarray(cfg.origin, jnp.float32)
    f = (points - origin) / cfg.voxel_size
    base = jnp.floor(f).astype(jnp.int32)
    frac = f - base
    corner = base[..., None, :] + jnp.asarray(_CORNERS)
    v = st.sample_voxels(
        cfg, state, corner, label_keep=label_keep, keep_unlabeled=keep_unlabeled
    )
    c = jnp.asarray(_CORNERS, jnp.float32)
    w = jnp.prod(
        jnp.where(c > 0, frac[..., None, :], 1.0 - frac[..., None, :]), axis=-1
    )
    known = jnp.all(v < SDF_UNKNOWN, axis=-1)
    return jnp.where(
        known, (w * jnp.where(v < SDF_UNKNOWN, v, 0.0)).sum(-1), 2 * SDF_UNKNOWN
    )


def raycast_depth(
    cfg: TSDFConfig,
    state: TSDFState,
    intrinsics: jax.Array,
    world_T_camera: jax.Array,
    image_hw: tuple[int, int],
    *,
    max_steps: int = 256,
    label_keep: Optional[jax.Array] = None,
    keep_unlabeled: jax.Array | bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Render camera-z depth of the TSDF surface by sphere tracing.

    ``intrinsics`` [3, 3], ``world_T_camera`` [7] (wxyz_xyz). Returns
    ``depth`` float32 [H, W] (0 where nothing was hit) and ``hit`` bool [H, W].
    A hit is the first + to - crossing of the trilinear SDF, refined by linear
    interpolation. Step: the known SDF (at least half a voxel), half the
    truncation distance through unobserved space.
    """
    h, w = image_hw
    v, u = jnp.meshgrid(jnp.arange(h), jnp.arange(w), indexing="ij")
    ray = jnp.stack(
        [
            (u + 0.5 - intrinsics[0, 2]) / intrinsics[0, 0],
            (v + 0.5 - intrinsics[1, 2]) / intrinsics[1, 1],
            jnp.ones((h, w)),
        ],
        axis=-1,
    ).reshape(-1, 3)
    T = jaxlie.SE3(world_T_camera)
    origin = T.translation()
    dirs = T.rotation() @ ray  # unnormalized: t is camera z
    scale = jnp.linalg.norm(dirs, axis=-1)
    vs, trunc = cfg.voxel_size, cfg.truncation_distance

    def body(_, carry):
        t, prev_t, prev_sdf, hit, t_hit = carry
        sdf = sample_trilinear(
            cfg,
            state,
            origin + dirs * t[:, None],
            label_keep=label_keep,
            keep_unlabeled=keep_unlabeled,
        )
        known = sdf < SDF_UNKNOWN
        prev_known = prev_sdf < SDF_UNKNOWN
        cross = ~hit & known & prev_known & (prev_sdf > 0.0) & (sdf <= 0.0)
        frac = prev_sdf / jnp.where(cross, prev_sdf - sdf, 1.0)
        t_hit = jnp.where(cross, prev_t + frac * (t - prev_t), t_hit)
        hit = hit | cross
        step_m = jnp.where(known, jnp.maximum(jnp.abs(sdf), 0.5 * vs), 0.5 * trunc)
        step_m = jnp.where(known & (sdf < 0.0), 0.5 * vs, step_m)
        t_next = jnp.where(hit, t, t + step_m / scale)
        return t_next, t, sdf, hit, t_hit

    n = ray.shape[0]
    t0 = jnp.full((n,), cfg.depth_minimum_distance, jnp.float32)
    init = (
        t0,
        t0,
        jnp.full((n,), 2 * SDF_UNKNOWN),
        jnp.zeros((n,), bool),
        jnp.zeros((n,)),
    )
    _, _, _, hit, t_hit = jax.lax.fori_loop(0, max_steps, body, init)
    hit = hit & (t_hit <= cfg.depth_maximum_distance)
    return jnp.where(hit, t_hit, 0.0).reshape(h, w), hit.reshape(h, w)


def surface_points(
    cfg: TSDFConfig,
    state: TSDFState,
    max_points: int,
    label_keep: Optional[jax.Array] = None,
    keep_unlabeled: jax.Array | bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Centres of surface voxels (``|sdf| <= 0.9 * voxel``), float32
    [max_points, 3] plus the valid count. Feeds prrax's point-cloud checker."""
    ijk, _ = st.pool_voxel_ijk(cfg, state)
    sdf = st.pool_combined_sdf(cfg, state, label_keep, keep_unlabeled)
    surf = ((sdf < SDF_UNKNOWN) & (jnp.abs(sdf) <= 0.9 * cfg.voxel_size)).reshape(-1)
    (idx,) = jnp.nonzero(surf, size=max_points, fill_value=-1)
    pts = st.voxel_centers(cfg, ijk.reshape(-1, 3)[jnp.maximum(idx, 0)])
    pts = jnp.where((idx >= 0)[:, None], pts, 0.0)
    return pts, jnp.minimum(surf.sum(), max_points)
