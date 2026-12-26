"""Blocked voxel storage shared by the dense and sparse TSDF backends.

Everything here is fixed-shape and jit-able. The two backends differ only in
:func:`allocate_blocks` and :func:`free_blocks`: dense storage maps block ``b``
to slot ``b`` forever, sparse storage hands out and reclaims slots.
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import numpy as np

from ._types import SDF_INF, TSDFConfig, TSDFState


# ---------------------------------------------------------------------------
# Index helpers
# ---------------------------------------------------------------------------


def local_offsets(cfg: TSDFConfig) -> np.ndarray:
    """int32 [block_voxels, 3]: voxel offset of each local index inside a block.
    Local index ``l = (lx * B + ly) * B + lz``."""
    b = cfg.block_size
    lx, ly, lz = np.meshgrid(np.arange(b), np.arange(b), np.arange(b), indexing="ij")
    return np.stack([lx, ly, lz], axis=-1).reshape(-1, 3).astype(np.int32)


def block_coords(cfg: TSDFConfig, block_id: jax.Array) -> jax.Array:
    """Flat block id -> int32 [..., 3] block coordinates."""
    _, nby, nbz = cfg.blocks_shape
    return jnp.stack(
        [block_id // (nby * nbz), (block_id // nbz) % nby, block_id % nbz], axis=-1
    ).astype(jnp.int32)


def block_id_of(cfg: TSDFConfig, bijk: jax.Array) -> jax.Array:
    _, nby, nbz = cfg.blocks_shape
    return (bijk[..., 0] * nby + bijk[..., 1]) * nbz + bijk[..., 2]


def world_to_voxel(cfg: TSDFConfig, points: jax.Array) -> jax.Array:
    """World points -> int32 [..., 3] index of the voxel whose centre is nearest."""
    origin = jnp.asarray(cfg.origin, jnp.float32)
    return jnp.floor((points - origin) / cfg.voxel_size + 0.5).astype(jnp.int32)


def voxel_in_grid(cfg: TSDFConfig, ijk: jax.Array) -> jax.Array:
    n = jnp.asarray(cfg.grid_shape, jnp.int32)
    return jnp.all((ijk >= 0) & (ijk < n), axis=-1)


def pool_voxel_ijk(cfg: TSDFConfig, state: TSDFState) -> tuple[jax.Array, jax.Array]:
    """Grid index of every pool voxel and whether it is a live, in-grid voxel.

    Returns ``ijk`` int32 [P, block_voxels, 3] and ``live`` bool [P, block_voxels].
    Free slots and the padding past the grid edge are not live.
    """
    blk = block_coords(cfg, jnp.maximum(state.pool_block, 0))
    ijk = blk[:, None, :] * cfg.block_size + jnp.asarray(local_offsets(cfg))[None]
    live = (state.pool_block >= 0)[:, None] & voxel_in_grid(cfg, ijk)
    return ijk, live


def voxel_centers(cfg: TSDFConfig, ijk: jax.Array) -> jax.Array:
    return (
        jnp.asarray(cfg.origin, jnp.float32) + ijk.astype(jnp.float32) * cfg.voxel_size
    )


def locate(cfg: TSDFConfig, state: TSDFState, ijk: jax.Array):
    """Grid voxel -> (slot, local index, found). ``found`` is False outside the
    grid or in an unallocated block; slot/local are then clamped to 0."""
    b = cfg.block_size
    inb = voxel_in_grid(cfg, ijk)
    safe = jnp.where(inb[..., None], ijk, 0)
    slot = state.block_to_pool[block_id_of(cfg, safe // b)]
    loc = safe % b
    local = (loc[..., 0] * b + loc[..., 1]) * b + loc[..., 2]
    found = inb & (slot >= 0)
    return jnp.maximum(slot, 0), local, found


# ---------------------------------------------------------------------------
# Voxel sampling (cuRobo V2 wp_tsdf_sample semantics)
# ---------------------------------------------------------------------------


def voxel_labels(state: TSDFState) -> jax.Array:
    """int32 [P, block_voxels]: argmax label, -1 where no label evidence."""
    lw = state.label_weight
    if lw.shape[-1] == 0:
        return jnp.full(lw.shape[:-1], -1, jnp.int32)
    return jnp.where(lw.sum(-1) > 0.0, jnp.argmax(lw, axis=-1), -1).astype(jnp.int32)


def dynamic_sdf_values(
    cfg: TSDFConfig,
    sdf_weight: jax.Array,
    weight: jax.Array,
    *,
    labels: jax.Array | None,
    label_keep: jax.Array | None,
    keep_unlabeled: jax.Array | bool,
) -> jax.Array:
    """Fused depth SDF, SDF_INF where unobserved or filtered out by label."""
    observed = weight > cfg.minimum_tsdf_weight
    sdf = jnp.where(observed, sdf_weight / jnp.where(observed, weight, 1.0), SDF_INF)
    if label_keep is not None and labels is not None:
        keep = jnp.where(
            labels >= 0, jnp.asarray(label_keep)[jnp.maximum(labels, 0)], keep_unlabeled
        )
        sdf = jnp.where(keep, sdf, SDF_INF)
    return sdf


def sample_voxels(
    cfg: TSDFConfig,
    state: TSDFState,
    ijk: jax.Array,
    *,
    static_only: bool = False,
    label_keep: jax.Array | None = None,
    keep_unlabeled: jax.Array | bool = True,
) -> jax.Array:
    """Combined SDF ``min(dynamic, static)`` at grid voxels; SDF_INF if unknown."""
    slot, local, found = locate(cfg, state, ijk)
    static = state.static_sdf[slot, local]
    if static_only:
        return jnp.where(found, static, SDF_INF)
    labels = voxel_labels(state)[slot, local] if label_keep is not None else None
    dyn = dynamic_sdf_values(
        cfg,
        state.sdf_weight[slot, local],
        state.weight[slot, local],
        labels=labels,
        label_keep=label_keep,
        keep_unlabeled=keep_unlabeled,
    )
    return jnp.where(found, jnp.minimum(dyn, static), SDF_INF)


def pool_combined_sdf(
    cfg: TSDFConfig,
    state: TSDFState,
    label_keep: jax.Array | None = None,
    keep_unlabeled: jax.Array | bool = True,
) -> jax.Array:
    """float32 [P, block_voxels] combined SDF of every pool voxel (SDF_INF if not live)."""
    _, live = pool_voxel_ijk(cfg, state)
    labels = voxel_labels(state) if label_keep is not None else None
    dyn = dynamic_sdf_values(
        cfg,
        state.sdf_weight,
        state.weight,
        labels=labels,
        label_keep=label_keep,
        keep_unlabeled=keep_unlabeled,
    )
    return jnp.where(live, jnp.minimum(dyn, state.static_sdf), SDF_INF)


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


def init_state(cfg: TSDFConfig) -> TSDFState:
    p, v, nb = cfg.num_pool_blocks, cfg.block_voxels, cfg.num_blocks
    if cfg.storage == "dense":
        block_to_pool = jnp.arange(nb, dtype=jnp.int32)
        pool_block = jnp.arange(nb, dtype=jnp.int32)
    else:
        block_to_pool = jnp.full((nb,), -1, jnp.int32)
        pool_block = jnp.full((p,), -1, jnp.int32)
    return TSDFState(
        block_to_pool=block_to_pool,
        pool_block=pool_block,
        sdf_weight=jnp.zeros((p, v), jnp.float32),
        weight=jnp.zeros((p, v), jnp.float32),
        static_sdf=jnp.full((p, v), SDF_INF, jnp.float32),
        static_count=jnp.zeros((p,), jnp.int32),
        label_weight=jnp.zeros((p, v, cfg.num_labels), jnp.float32),
        frame=jnp.zeros((), jnp.int32),
        allocation_failures=jnp.zeros((), jnp.int32),
    )


def allocate_blocks(cfg: TSDFConfig, state: TSDFState, touched: jax.Array) -> TSDFState:
    """Give every touched block a pool slot (sparse); a no-op for dense storage.

    Newly allocated slots are already clean: slots are cleared when freed.
    Blocks that find the pool full stay unallocated and are counted in
    ``allocation_failures`` (cuRobo V2 behaviour).
    """
    if cfg.storage == "dense":
        return state
    p = cfg.num_pool_blocks
    new = touched & (state.block_to_pool < 0)
    rank = jnp.cumsum(new) - 1
    free_slots = jnp.nonzero(state.pool_block < 0, size=p, fill_value=-1)[0]
    n_free = (state.pool_block < 0).sum()
    granted = new & (rank < n_free)
    slot = jnp.where(granted, free_slots[jnp.clip(rank, 0, p - 1)], -1)
    block_ids = jnp.arange(cfg.num_blocks, dtype=jnp.int32)
    return jdc.replace(
        state,
        block_to_pool=jnp.where(granted, slot, state.block_to_pool),
        pool_block=state.pool_block.at[jnp.where(granted, slot, p)].set(
            block_ids, mode="drop"
        ),
        allocation_failures=state.allocation_failures
        + (new & ~granted).sum().astype(jnp.int32),
    )


def clear_dynamic(state: TSDFState, slots_mask: jax.Array) -> TSDFState:
    """Zero the depth and label channels of the slots in ``slots_mask`` [P]."""
    m = slots_mask[:, None]
    return jdc.replace(
        state,
        sdf_weight=jnp.where(m, 0.0, state.sdf_weight),
        weight=jnp.where(m, 0.0, state.weight),
        label_weight=jnp.where(m[..., None], 0.0, state.label_weight),
    )


def free_blocks(cfg: TSDFConfig, state: TSDFState, slots_mask: jax.Array) -> TSDFState:
    """Clear the slots in ``slots_mask``. Sparse storage also returns them to
    the free list and unmaps their blocks; dense storage keeps the mapping."""
    state = clear_dynamic(state, slots_mask)
    if cfg.storage == "dense":
        return state
    nb = cfg.num_blocks
    blocks = jnp.where(slots_mask & (state.pool_block >= 0), state.pool_block, nb)
    return jdc.replace(
        state,
        block_to_pool=state.block_to_pool.at[blocks].set(-1, mode="drop"),
        pool_block=jnp.where(slots_mask, -1, state.pool_block),
        static_sdf=jnp.where(slots_mask[:, None], SDF_INF, state.static_sdf),
        static_count=jnp.where(slots_mask, 0, state.static_count),
    )


def reset(cfg: TSDFConfig, state: TSDFState, keep_static: bool = True) -> TSDFState:
    """Forget all depth observations. Static obstacles survive unless
    ``keep_static`` is False. Sparse slots without static content are freed."""
    if not keep_static:
        return init_state(cfg)
    allocated = state.pool_block >= 0
    state = clear_dynamic(state, allocated)
    state = free_blocks(cfg, state, allocated & (state.static_count == 0))
    return jdc.replace(state, frame=jnp.zeros((), jnp.int32))


def block_bounds(cfg: TSDFConfig, bijk: jax.Array) -> tuple[jax.Array, jax.Array]:
    """World AABB (min, max) covered by the voxels of blocks ``bijk`` [..., 3]."""
    lo = voxel_centers(cfg, bijk * cfg.block_size) - 0.5 * cfg.voxel_size
    return lo, lo + cfg.block_size * cfg.voxel_size


def clear_region(
    cfg: TSDFConfig, state: TSDFState, aabb_min: jax.Array, aabb_max: jax.Array
) -> TSDFState:
    """Zero depth data in every allocated block whose volume intersects the
    world AABB (cuRobo V2 ``clear_region``: whole blocks, static kept)."""
    blk = block_coords(cfg, jnp.maximum(state.pool_block, 0))
    lo, hi = block_bounds(cfg, blk)
    hit = jnp.all((hi > aabb_min) & (lo < aabb_max), axis=-1) & (state.pool_block >= 0)
    return clear_dynamic(state, hit)


def stamp_static(
    cfg: TSDFConfig, state: TSDFState, sdf_fn: Callable[[jax.Array], jax.Array]
) -> TSDFState:
    """Write an analytic obstacle into the static channel (cuRobo V2 stamping).

    ``sdf_fn`` maps world points [..., 3] to signed distance [...] (negative
    inside). Blocks whose centre is within ``trunc + half block diagonal`` of
    the surface are allocated; voxels with ``|sdf| <= trunc`` take
    ``min(existing, clip(sdf, -trunc, trunc))``. Static data never decays and
    survives :func:`reset`.
    """
    trunc = cfg.truncation_distance
    all_blocks = block_coords(cfg, jnp.arange(cfg.num_blocks, dtype=jnp.int32))
    lo, hi = block_bounds(cfg, all_blocks)
    block_sdf = sdf_fn(0.5 * (lo + hi))
    touched = block_sdf <= trunc + 0.5 * np.sqrt(3.0) * cfg.block_size * cfg.voxel_size
    state = allocate_blocks(cfg, state, touched)

    ijk, live = pool_voxel_ijk(cfg, state)
    sdf = sdf_fn(voxel_centers(cfg, ijk))
    write = live & (jnp.abs(sdf) <= trunc)
    new_static = jnp.where(
        write,
        jnp.minimum(state.static_sdf, jnp.clip(sdf, -trunc, trunc)),
        state.static_sdf,
    )
    return jdc.replace(
        state,
        static_sdf=new_static,
        static_count=(new_static < SDF_INF).sum(-1).astype(jnp.int32),
    )
