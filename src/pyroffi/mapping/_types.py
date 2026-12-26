"""Configuration, observation and state types for the TSDF mapper.

Grid convention (shared with :class:`pyroffi.collision.ESDFWorldGeom`): voxel
``(i, j, k)`` is centred at ``origin + (i, j, k) * voxel_size``, and a world
point belongs to the voxel whose centre is nearest, i.e.
``floor((p - origin) / voxel_size + 0.5)``.

Storage is blocked: the grid is cut into ``block_size**3`` blocks, and voxel
data lives in a pool of ``[num_pool_blocks, block_size**3]`` slots.

* ``storage="dense"`` gives every block a fixed pool slot (identity mapping),
  so the whole grid is resident.
* ``storage="sparse"`` allocates a pool slot only for blocks a depth ray has
  touched (or a static obstacle overlaps), up to ``max_blocks``, and returns
  slots to a free list when decay empties them. A block's slot is found
  through a direct ``block -> slot`` table rather than cuRobo V2's hash
  table, which is O(1), collision-free and jit-friendly. That works because
  the map is a bounded grid, like cuRobo V2's own. The table costs 4 bytes
  per block (a 1024^3-voxel grid with 8^3 blocks needs 8 MiB).

Both backends run the same integration, decay, ESDF, mesh and raycast code;
only allocation differs.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Literal, Optional

import jax
import jax_dataclasses as jdc
import numpy as np

SDF_INF = 1e10
"""Sentinel for "no information" (unobserved, or no static obstacle). Matches
cuRobo V2's ``SDF_INFINITY``; anything above ``SDF_UNKNOWN`` counts as unknown."""

SDF_UNKNOWN = 1e9


@dataclasses.dataclass(frozen=True)
class TSDFConfig:
    """Static description of a TSDF map. Hashable, so it can be a jit static arg.

    Defaults follow cuRobo V2's ``MapperCfg``, except ``block_size``: cuRobo
    uses 4, and 8 is used here to keep the block table small.
    """

    grid_shape: tuple[int, int, int]
    """TSDF voxels per axis (x, y, z)."""
    origin: tuple[float, float, float]
    """World position of voxel (0, 0, 0)'s centre, metres."""
    voxel_size: float
    """TSDF voxel edge length, metres."""

    truncation_distance: float = 0.04
    minimum_tsdf_weight: float = 0.1
    """A voxel counts as observed once its accumulated weight exceeds this."""
    depth_minimum_distance: float = 0.1
    depth_maximum_distance: float = 10.0

    time_decay: float = 1.0
    """Weight multiplier applied to every block each frame (1.0 = persist)."""
    frustum_decay: float = 1.0
    """Extra multiplier for blocks inside any camera frustum (1.0 = none)."""

    storage: Literal["dense", "sparse"] = "dense"
    block_size: int = 8
    max_blocks: Optional[int] = None
    """Sparse pool capacity in blocks. Defaults to every block in the grid."""

    num_labels: int = 0
    """Number of semantic label classes accumulated per voxel (0 disables)."""

    esdf_grid_shape: Optional[tuple[int, int, int]] = None
    """ESDF voxels per axis. Defaults to the TSDF grid."""
    esdf_origin: Optional[tuple[float, float, float]] = None
    """World position of ESDF voxel (0, 0, 0)'s centre. Defaults to ``origin``."""
    esdf_voxel_size: Optional[float] = None
    """ESDF voxel edge length. Defaults to ``voxel_size``."""
    seeding_method: Literal["gather", "scatter"] = "gather"
    edt_solver: Literal["pba", "jfa"] = "pba"
    adjacent_skip_steps: float = 1.0
    """Sign re-sampling offset toward the nearest site, in ESDF voxels (cuRobo V2)."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "grid_shape", tuple(int(n) for n in self.grid_shape))
        object.__setattr__(self, "origin", tuple(float(v) for v in self.origin))
        if self.esdf_grid_shape is not None:
            object.__setattr__(
                self, "esdf_grid_shape", tuple(int(n) for n in self.esdf_grid_shape)
            )
        if self.esdf_origin is not None:
            object.__setattr__(
                self, "esdf_origin", tuple(float(v) for v in self.esdf_origin)
            )
        if len(self.grid_shape) != 3 or min(self.grid_shape) < 1:
            raise ValueError(
                f"grid_shape must be 3 positive ints, got {self.grid_shape}"
            )
        if self.voxel_size <= 0 or self.truncation_distance <= 0:
            raise ValueError("voxel_size and truncation_distance must be positive")
        b = self.block_size
        if b < 1 or b > 32 or (b & (b - 1)) != 0:
            raise ValueError(f"block_size must be 1 or a power of 2 up to 32, got {b}")
        if self.storage not in ("dense", "sparse"):
            raise ValueError(
                f"storage must be 'dense' or 'sparse', got {self.storage!r}"
            )
        if self.storage == "dense" and self.max_blocks is not None:
            raise ValueError("max_blocks only applies to storage='sparse'")
        if self.max_blocks is not None and self.max_blocks < 1:
            raise ValueError("max_blocks must be positive")
        if not (0.0 < self.time_decay <= 1.0 and 0.0 < self.frustum_decay <= 1.0):
            raise ValueError("time_decay and frustum_decay must be in (0, 1]")
        if self.num_labels < 0:
            raise ValueError("num_labels must be >= 0")
        if self.seeding_method not in ("gather", "scatter"):
            raise ValueError(f"unknown seeding_method {self.seeding_method!r}")
        if self.edt_solver not in ("pba", "jfa"):
            raise ValueError(f"unknown edt_solver {self.edt_solver!r}")
        if max(self.esdf_shape) > 1024:
            raise ValueError(
                f"ESDF grid {self.esdf_shape} exceeds the 1024-per-axis site packing limit"
            )

    # --- derived geometry -------------------------------------------------
    @property
    def blocks_shape(self) -> tuple[int, int, int]:
        b = self.block_size
        return tuple(math.ceil(n / b) for n in self.grid_shape)  # type: ignore[return-value]

    @property
    def num_blocks(self) -> int:
        return int(np.prod(self.blocks_shape))

    @property
    def num_pool_blocks(self) -> int:
        if self.storage == "dense":
            return self.num_blocks
        return min(self.max_blocks or self.num_blocks, self.num_blocks)

    @property
    def block_voxels(self) -> int:
        return self.block_size**3

    @property
    def esdf_shape(self) -> tuple[int, int, int]:
        return self.esdf_grid_shape or self.grid_shape

    @property
    def esdf_origin_xyz(self) -> tuple[float, float, float]:
        return self.esdf_origin or self.origin

    @property
    def esdf_voxel(self) -> float:
        return float(self.esdf_voxel_size or self.voxel_size)

    @property
    def ray_step(self) -> float:
        """Block-allocation sample spacing along a ray (cuRobo V2: block diagonal / 1.42)."""
        return self.block_size * self.voxel_size / 1.42

    @property
    def ray_samples(self) -> int:
        """Samples per pixel spanning ``[d - trunc, d + trunc + step]``."""
        return (
            int(
                math.floor(
                    (2 * self.truncation_distance + self.ray_step) / self.ray_step
                )
            )
            + 1
        )

    @property
    def recycle_threshold(self) -> float:
        """Block weight sum below which a decayed block is freed (cuRobo V2 scaling)."""
        return 0.01 * self.block_voxels / 512.0


@jdc.pytree_dataclass
class DepthObservation:
    """One synchronized frame from ``C`` depth cameras (OpenCV camera frame:
    +z forward, +x right, +y down).

    A pixel is integrated only if its depth is inside
    ``[depth_minimum_distance, depth_maximum_distance]`` and, when given,
    ``valid`` is True. Use ``valid`` to drop pixels outright (for example the
    robot's own body); use ``labels`` to keep the geometry but tag it.
    """

    depth: jax.Array
    """float32 [C, H, W] depth along the camera z axis, metres."""
    intrinsics: jax.Array
    """float32 [C, 3, 3] pinhole intrinsics."""
    world_T_camera: jax.Array
    """float32 [C, 7] camera poses as jaxlie ``wxyz_xyz``."""
    valid: Optional[jax.Array] = None
    """bool [C, H, W] pixel mask, or None for all pixels."""
    labels: Optional[jax.Array] = None
    """int32 [C, H, W] label per pixel in ``[0, num_labels)``; -1 for none."""


@jdc.pytree_dataclass
class TSDFState:
    """Mutable map contents. Every array has a fixed shape set by the config.

    ``sdf_weight`` holds the running sum of ``sdf * weight`` and ``weight``
    the summed weight, as in cuRobo V2, so decay scales both and the fused
    SDF is ``sdf_weight / weight``.
    """

    block_to_pool: jax.Array
    """int32 [num_blocks]: pool slot of each grid block, -1 if unallocated."""
    pool_block: jax.Array
    """int32 [num_pool_blocks]: grid block held by each slot, -1 if free."""
    sdf_weight: jax.Array
    """float32 [num_pool_blocks, block_voxels]."""
    weight: jax.Array
    """float32 [num_pool_blocks, block_voxels]."""
    static_sdf: jax.Array
    """float32 [num_pool_blocks, block_voxels]: stamped static SDF, SDF_INF if none."""
    static_count: jax.Array
    """int32 [num_pool_blocks]: stamped voxels per slot (stamped slots are never recycled)."""
    label_weight: jax.Array
    """float32 [num_pool_blocks, block_voxels, num_labels]."""
    frame: jax.Array
    """int32 []: frames integrated so far."""
    allocation_failures: jax.Array
    """int32 []: blocks that needed a slot when the sparse pool was full."""

    @property
    def num_allocated(self) -> jax.Array:
        return (self.pool_block >= 0).sum()
