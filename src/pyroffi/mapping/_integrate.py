"""Projective depth-camera TSDF integration and weight decay.

A port of cuRobo V2's camera integrator
(``builder_camera_integrate.py``, ``wp_integrate_common.py``, ``wp_decay.py``):

1. **Decay** (skipped on the first frame): every allocated block's weights are
   multiplied by ``time_decay``, and by ``frustum_decay`` too when the block's
   bounding sphere is inside any camera frustum. Blocks whose total weight
   falls below ``recycle_threshold`` and hold no static data are freed.
2. **Allocate**: each valid pixel marches ``ray_samples`` points from
   ``max(d - trunc, d_min)`` to ``d + trunc + step`` (step = block diagonal /
   1.42) and marks the blocks they land in.
3. **Update**: every voxel of a touched block is projected into each camera;
   with measured depth ``d`` at its pixel and voxel depth ``z``,
   ``sdf = d - z`` is fused if ``sdf >= -trunc``, clamped to ``trunc``, with
   weight ``max(pixel coverage, 1)`` where coverage is the voxel's footprint
   in pixels (cuRobo V2's base weight is 1).

Labels (not in cuRobo V2's integrator): a labelled pixel adds the voxel's
fusion weight to that label's accumulator when ``|sdf| < trunc``, i.e. only
in the surface band, so a voxel's label is the label of the surface it sits
on.

Divergence: cuRobo V2 keeps weights in float16, here they are float32.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import jaxlie

from . import _storage as st
from ._types import DepthObservation, TSDFConfig, TSDFState


def _pixel_valid(cfg: TSDFConfig, obs: DepthObservation) -> jax.Array:
    d = obs.depth
    ok = (d >= cfg.depth_minimum_distance) & (d <= cfg.depth_maximum_distance)
    if obs.valid is not None:
        ok = ok & obs.valid
    return ok


def touched_blocks(cfg: TSDFConfig, obs: DepthObservation) -> jax.Array:
    """bool [num_blocks]: blocks any valid pixel's truncation band passes through."""
    c, h, w = obs.depth.shape
    trunc, step, s = cfg.truncation_distance, cfg.ray_step, cfg.ray_samples
    v, u = jnp.meshgrid(jnp.arange(h), jnp.arange(w), indexing="ij")
    fx = obs.intrinsics[:, 0, 0, None, None]
    fy = obs.intrinsics[:, 1, 1, None, None]
    cx = obs.intrinsics[:, 0, 2, None, None]
    cy = obs.intrinsics[:, 1, 2, None, None]
    ray = jnp.stack(
        [(u + 0.5 - cx) / fx, (v + 0.5 - cy) / fy, jnp.ones((c, h, w))], axis=-1
    )  # [C,H,W,3]
    d = obs.depth
    z0 = jnp.maximum(d - trunc, cfg.depth_minimum_distance)
    z = z0[..., None] + jnp.arange(s, dtype=jnp.float32) * step  # [C,H,W,S]
    ok = _pixel_valid(cfg, obs)[..., None] & (z <= (d + trunc + step)[..., None])
    pts_cam = ray[..., None, :] * z[..., None]  # [C,H,W,S,3]
    T = jaxlie.SE3(obs.world_T_camera)
    pts = jax.vmap(lambda t, p: t @ p.reshape(-1, 3))(T, pts_cam).reshape(pts_cam.shape)
    ijk = st.world_to_voxel(cfg, pts)
    ok = ok & st.voxel_in_grid(cfg, ijk)
    bid = st.block_id_of(cfg, jnp.where(ok[..., None], ijk, 0) // cfg.block_size)
    bid = jnp.where(ok, bid, cfg.num_blocks)
    return jnp.zeros((cfg.num_blocks,), bool).at[bid.reshape(-1)].set(True, mode="drop")


def _project_voxels(cfg: TSDFConfig, obs: DepthObservation, centers: jax.Array):
    """Per-camera fused contribution of each voxel.

    Returns (sdf_w, w, label_w) summed over cameras, shaped like
    ``centers[..., 0]`` (label_w has a trailing num_labels axis).
    """
    c, h, w = obs.depth.shape
    trunc = cfg.truncation_distance
    valid_px = _pixel_valid(cfg, obs)
    flat = centers.reshape(-1, 3)

    def one_camera(T_wxyz_xyz, K, depth, valid, labels):
        p = jaxlie.SE3(T_wxyz_xyz).inverse() @ flat
        z = p[:, 2]
        front = z > cfg.depth_minimum_distance
        zs = jnp.where(front, z, 1.0)
        u = K[0, 0] * p[:, 0] / zs + K[0, 2]
        v = K[1, 1] * p[:, 1] / zs + K[1, 2]
        px = jnp.floor(u).astype(jnp.int32)
        py = jnp.floor(v).astype(jnp.int32)
        inimg = front & (px >= 0) & (px < w) & (py >= 0) & (py < h)
        pxc, pyc = jnp.clip(px, 0, w - 1), jnp.clip(py, 0, h - 1)
        dm = depth[pyc, pxc]
        sdf = dm - z
        ok = inimg & valid[pyc, pxc] & (sdf >= -trunc)
        cover = (K[0, 0] * cfg.voxel_size / zs) * (K[1, 1] * cfg.voxel_size / zs)
        wt = jnp.where(ok, jnp.maximum(cover, 1.0), 0.0)
        sw = wt * jnp.minimum(sdf, trunc)
        if cfg.num_labels:
            lab = labels[pyc, pxc]
            band = ok & (jnp.abs(sdf) < trunc) & (lab >= 0)
            lw = jax.nn.one_hot(lab, cfg.num_labels) * jnp.where(band, wt, 0.0)[:, None]
        else:
            lw = jnp.zeros((flat.shape[0], 0), jnp.float32)
        return sw, wt, lw

    labels = (
        obs.labels if obs.labels is not None else jnp.full((c, h, w), -1, jnp.int32)
    )
    sw, wt, lw = jax.vmap(one_camera)(
        obs.world_T_camera, obs.intrinsics, obs.depth, valid_px, labels
    )
    shape = centers.shape[:-1]
    return (
        sw.sum(0).reshape(shape),
        wt.sum(0).reshape(shape),
        lw.sum(0).reshape(*shape, cfg.num_labels),
    )


def blocks_in_frustum(
    cfg: TSDFConfig, state: TSDFState, obs: DepthObservation
) -> jax.Array:
    """bool [P]: allocated slots whose block's bounding sphere is in any camera's
    frustum (cuRobo V2 ``mark_blocks_in_frustum_kernel``)."""
    _, h, w = obs.depth.shape
    blk = st.block_coords(cfg, jnp.maximum(state.pool_block, 0))
    lo, hi = st.block_bounds(cfg, blk)
    center = 0.5 * (lo + hi)
    radius = 0.866 * cfg.block_size * cfg.voxel_size

    def one_camera(T_wxyz_xyz, K):
        p = jaxlie.SE3(T_wxyz_xyz).inverse() @ center
        z = p[:, 2]
        near_ok = z + radius >= cfg.depth_minimum_distance
        far_ok = z - radius <= cfg.depth_maximum_distance
        zs = jnp.where(z < 0.01, 1.0, z)
        u = K[0, 0] * p[:, 0] / zs + K[0, 2]
        v = K[1, 1] * p[:, 1] / zs + K[1, 2]
        rx = K[0, 0] * radius / zs
        ry = K[1, 1] * radius / zs
        in_img = (u + rx >= 0) & (u - rx <= w) & (v + ry >= 0) & (v - ry <= h)
        return near_ok & far_ok & ((z < 0.01) | in_img)

    hit = jax.vmap(one_camera)(obs.world_T_camera, obs.intrinsics).any(0)
    return hit & (state.pool_block >= 0)


def decay(cfg: TSDFConfig, state: TSDFState, obs: DepthObservation) -> TSDFState:
    """Frame decay followed by recycling of emptied blocks. Static data is untouched."""
    if cfg.time_decay >= 1.0 and cfg.frustum_decay >= 1.0:
        return state
    factor = jnp.full((cfg.num_pool_blocks,), cfg.time_decay, jnp.float32)
    if cfg.frustum_decay < 1.0:
        factor = jnp.where(
            blocks_in_frustum(cfg, state, obs), factor * cfg.frustum_decay, factor
        )
    factor = jnp.where(state.frame > 0, factor, 1.0)
    state = jdc.replace(
        state,
        sdf_weight=state.sdf_weight * factor[:, None],
        weight=state.weight * factor[:, None],
        label_weight=state.label_weight * factor[:, None, None],
    )
    empty = (
        (state.pool_block >= 0)
        & (state.weight.sum(-1) < cfg.recycle_threshold)
        & (state.static_count == 0)
        & (state.frame > 0)
    )
    return st.free_blocks(cfg, state, empty)


def integrate(cfg: TSDFConfig, state: TSDFState, obs: DepthObservation) -> TSDFState:
    """Decay, allocate and fuse one multi-camera depth frame."""
    state = decay(cfg, state, obs)
    touched = touched_blocks(cfg, obs)
    state = st.allocate_blocks(cfg, state, touched)

    ijk, live = st.pool_voxel_ijk(cfg, state)
    visible = live & touched[jnp.maximum(state.pool_block, 0)][:, None]
    sw, wt, lw = _project_voxels(cfg, obs, st.voxel_centers(cfg, ijk))
    return jdc.replace(
        state,
        sdf_weight=state.sdf_weight + jnp.where(visible, sw, 0.0),
        weight=state.weight + jnp.where(visible, wt, 0.0),
        label_weight=state.label_weight + jnp.where(visible[..., None], lw, 0.0),
        frame=state.frame + 1,
    )
