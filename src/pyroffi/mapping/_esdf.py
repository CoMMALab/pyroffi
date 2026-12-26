"""TSDF -> ESDF, a port of cuRobo V2's ``builder_esdf.py`` / ``integrator_esdf.py``.

The ESDF grid may be coarser than the TSDF grid and placed anywhere
(``esdf_grid_shape`` / ``esdf_origin`` / ``esdf_voxel_size``).

Seeding marks an ESDF voxel as a site if the TSDF there is a surface voxel
(``|sdf| <= 0.9 * tsdf_voxel``) or a truncation-boundary voxel
(``sdf < -(trunc - 1.1 * tsdf_voxel)``). The second rule anchors the far side
of the truncated band so the inside stays consistently signed.

* ``seeding_method="gather"`` (default): each ESDF voxel probes the TSDF at its
  centre and its 6 face centres, which gives a dilated band about 1.5 voxels
  thick.
* ``seeding_method="scatter"``: each TSDF seed voxel marks the single ESDF
  cell containing it.

Propagation reuses :func:`pyroffi.collision._esdf.pba_propagate_jax` /
``jfa_propagate_jax`` unchanged.

Distance: magnitude is the Euclidean distance between ESDF voxel centres, to
the nearest site. The sign comes from the static TSDF channel at the point
``adjacent_skip_steps`` voxels from the site toward the query voxel. If that
is unknown, it comes from the combined TSDF at the query voxel itself, and
an unknown query voxel is positive (free). Voxels no site reaches get
``1e4``. All of this matches cuRobo V2, including its choice to re-sample
only the static channel at the offset point.

Label filtering is not in cuRobo V2's mapper. It follows curobo_deploy's
semantic ESDF query: ``label_keep[l]`` says whether depth voxels whose
argmax label is ``l`` count as obstacles, and ``keep_unlabeled`` covers voxels
without label evidence. Both are runtime arrays, so changing the filter does
not recompile.

A TSDF limitation that is inherited, not fixed: space behind an observed
surface deeper than the truncation band is never observed, so it reads as
free. A thick object therefore has a negative shell, not a negative
interior.
"""

from __future__ import annotations

from typing import Optional

import jax
import jax.numpy as jnp

from ..collision._esdf import ESDFWorldGeom, jfa_propagate_jax, pba_propagate_jax
from . import _storage as st
from ._types import SDF_UNKNOWN, TSDFConfig, TSDFState


def _esdf_index_grid(shape) -> jax.Array:
    ii, jj, kk = jnp.meshgrid(*(jnp.arange(n) for n in shape), indexing="ij")
    return jnp.stack([ii, jj, kk], axis=-1).astype(jnp.int32)


def _esdf_centers(cfg: TSDFConfig, eijk: jax.Array) -> jax.Array:
    return (
        jnp.asarray(cfg.esdf_origin_xyz, jnp.float32)
        + eijk.astype(jnp.float32) * cfg.esdf_voxel
    )


def _is_seed(cfg: TSDFConfig, sdf: jax.Array) -> jax.Array:
    vs, trunc = cfg.voxel_size, cfg.truncation_distance
    known = sdf < SDF_UNKNOWN
    return known & ((jnp.abs(sdf) <= 0.9 * vs) | (sdf < -(trunc - 1.1 * vs)))


def seed_mask(
    cfg: TSDFConfig,
    state: TSDFState,
    label_keep: Optional[jax.Array] = None,
    keep_unlabeled: jax.Array | bool = True,
) -> jax.Array:
    """bool [esdf_shape]: ESDF site voxels."""
    shape = cfg.esdf_shape
    if cfg.seeding_method == "gather":
        centers = _esdf_centers(cfg, _esdf_index_grid(shape))
        h = 0.5 * cfg.esdf_voxel
        offsets = jnp.array(
            [
                [0, 0, 0],
                [h, 0, 0],
                [-h, 0, 0],
                [0, h, 0],
                [0, -h, 0],
                [0, 0, h],
                [0, 0, -h],
            ],
            jnp.float32,
        )
        probes = centers[..., None, :] + offsets  # [*shape, 7, 3]
        sdf = st.sample_voxels(
            cfg,
            state,
            st.world_to_voxel(cfg, probes),
            label_keep=label_keep,
            keep_unlabeled=keep_unlabeled,
        )
        return _is_seed(cfg, sdf).any(-1)

    # scatter: every live TSDF voxel that is a seed marks its ESDF cell.
    ijk, _ = st.pool_voxel_ijk(cfg, state)
    sdf = st.pool_combined_sdf(
        cfg, state, label_keep=label_keep, keep_unlabeled=keep_unlabeled
    )
    world = st.voxel_centers(cfg, ijk)
    eo = jnp.asarray(cfg.esdf_origin_xyz, jnp.float32)
    e = jnp.floor((world - eo) / cfg.esdf_voxel + 0.5).astype(jnp.int32)
    total = shape[0] * shape[1] * shape[2]
    ok = _is_seed(cfg, sdf) & jnp.all((e >= 0) & (e < jnp.asarray(shape)), axis=-1)
    flat = (e[..., 0] * shape[1] + e[..., 1]) * shape[2] + e[..., 2]
    flat = jnp.where(ok, flat, total)
    out = jnp.zeros((total,), bool).at[flat.reshape(-1)].set(True, mode="drop")
    return out.reshape(shape)


def _sample_at_esdf(
    cfg: TSDFConfig,
    state: TSDFState,
    eijk: jax.Array,
    *,
    static_only: bool = False,
    label_keep: Optional[jax.Array] = None,
    keep_unlabeled: jax.Array | bool = True,
) -> jax.Array:
    """TSDF sample at ESDF voxel centres."""
    return st.sample_voxels(
        cfg,
        state,
        st.world_to_voxel(cfg, _esdf_centers(cfg, eijk)),
        static_only=static_only,
        label_keep=label_keep,
        keep_unlabeled=keep_unlabeled,
    )


def distance_from_sites(
    cfg: TSDFConfig,
    state: TSDFState,
    site_xyz: jax.Array,
    has_site: jax.Array,
    *,
    label_keep: Optional[jax.Array] = None,
    keep_unlabeled: jax.Array | bool = True,
    unobserved_fill: float = 1e4,
) -> jax.Array:
    """float32 [esdf_shape] signed distance (cuRobo V2 ``compute_esdf_from_min_tsdf``)."""
    shape = cfg.esdf_shape
    q = _esdf_index_grid(shape)
    diff = (q - site_xyz).astype(jnp.float32)
    dist_vox = jnp.sqrt(jnp.sum(diff * diff, axis=-1))
    edt = dist_vox * cfg.esdf_voxel

    sign_sdf = jnp.full(shape, 2 * SDF_UNKNOWN, jnp.float32)
    if cfg.adjacent_skip_steps > 0.0:
        step = diff / jnp.maximum(dist_vox, 1e-6)[..., None] * cfg.adjacent_skip_steps
        adj = site_xyz + jnp.round(step).astype(jnp.int32)
        in_e = jnp.all((adj >= 0) & (adj < jnp.asarray(shape)), axis=-1)
        static = _sample_at_esdf(cfg, state, adj, static_only=True)
        sign_sdf = jnp.where((dist_vox > 1.0) & in_e, static, sign_sdf)
    here = _sample_at_esdf(
        cfg, state, q, label_keep=label_keep, keep_unlabeled=keep_unlabeled
    )
    sign_sdf = jnp.where(sign_sdf > SDF_UNKNOWN, here, sign_sdf)
    signed = jnp.where(sign_sdf < 0.0, -edt, edt)
    return jnp.where(has_site, signed, jnp.float32(unobserved_fill))


def compute_esdf(
    cfg: TSDFConfig,
    state: TSDFState,
    label_keep: Optional[jax.Array] = None,
    keep_unlabeled: jax.Array | bool = True,
) -> ESDFWorldGeom:
    """Seed -> propagate -> distance, wrapped as an :class:`ESDFWorldGeom`."""
    seeds = seed_mask(cfg, state, label_keep, keep_unlabeled)
    propagate = pba_propagate_jax if cfg.edt_solver == "pba" else jfa_propagate_jax
    site_xyz, has_site = propagate(seeds)
    grid = distance_from_sites(
        cfg,
        state,
        site_xyz,
        has_site,
        label_keep=label_keep,
        keep_unlabeled=keep_unlabeled,
    )
    return ESDFWorldGeom(
        grid=grid,
        origin=jnp.asarray(cfg.esdf_origin_xyz, jnp.float32),
        voxel_size=cfg.esdf_voxel,
    )
