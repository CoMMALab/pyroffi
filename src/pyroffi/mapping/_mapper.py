"""User-facing TSDF mapper: one config, jit-compiled operations on a state."""

from __future__ import annotations

import functools
from typing import Callable, Optional, Sequence

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from ..collision._esdf import ESDFWorldGeom
from . import _esdf, _extract, _integrate
from . import _storage as st
from ._types import DepthObservation, TSDFConfig, TSDFState


class TSDFMapper:
    """Depth fusion into a TSDF, and ESDF / mesh / depth / points read-outs.

    The mapper holds no map data. Every method takes a :class:`TSDFState` and
    returns a new one or a read-out, so states can be snapshotted by keeping a
    reference (for example, to freeze the world a planner sees).

    Example::

        cfg = TSDFConfig(grid_shape=(80, 80, 60), origin=(-0.4, -0.4, 0.0),
                         voxel_size=0.01, storage="sparse", max_blocks=4000)
        mapper = TSDFMapper(cfg)
        state = mapper.init()
        state = mapper.stamp_static(state, box_sdf(center, half_extents))
        state = mapper.integrate(state, DepthObservation(depth, K, world_T_cam))
        esdf = mapper.compute_esdf(state)        # -> ESDFWorldGeom for pyroffi
        pts, n = mapper.surface_points(state, 200_000)   # -> prrax point cloud

    Label filters (``label_keep`` bool [num_labels], ``keep_unlabeled``) are
    runtime inputs: changing them does not recompile.
    """

    def __init__(self, config: TSDFConfig):
        self.config = config
        cfg = config
        self._integrate = jax.jit(functools.partial(_integrate.integrate, cfg))
        self._reset = jax.jit(
            functools.partial(st.reset, cfg), static_argnames="keep_static"
        )
        self._clear_region = jax.jit(functools.partial(st.clear_region, cfg))
        self._esdf_grid = jax.jit(functools.partial(self._esdf_grid_impl, cfg))
        self._mesh = jax.jit(
            functools.partial(_extract.extract_mesh, cfg),
            static_argnames="max_triangles",
        )
        self._raycast = jax.jit(
            functools.partial(_extract.raycast_depth, cfg),
            static_argnames=("image_hw", "max_steps"),
        )
        self._points = jax.jit(
            functools.partial(_extract.surface_points, cfg),
            static_argnames="max_points",
        )

    @staticmethod
    def _esdf_grid_impl(cfg, state, label_keep, keep_unlabeled):
        return _esdf.compute_esdf(cfg, state, label_keep, keep_unlabeled).grid

    def _filter(self, label_keep, keep_unlabeled):
        if label_keep is None:
            return None, True
        label_keep = jnp.asarray(label_keep, bool)
        if label_keep.shape != (self.config.num_labels,):
            raise ValueError(
                f"label_keep must have shape ({self.config.num_labels},), got {label_keep.shape}"
            )
        return label_keep, jnp.asarray(keep_unlabeled, bool)

    # --- map updates ------------------------------------------------------
    def init(self) -> TSDFState:
        return st.init_state(self.config)

    def integrate(self, state: TSDFState, observation: DepthObservation) -> TSDFState:
        """Decay, then fuse one frame from ``C`` cameras."""
        if observation.labels is not None and self.config.num_labels == 0:
            raise ValueError("observation has labels but config.num_labels == 0")
        return self._integrate(state, observation)

    def stamp_static(
        self, state: TSDFState, sdf_fn: Callable[[jax.Array], jax.Array]
    ) -> TSDFState:
        """Add an analytic obstacle (e.g. :func:`box_sdf`) to the static channel."""
        return jax.jit(functools.partial(st.stamp_static, self.config, sdf_fn=sdf_fn))(
            state
        )

    def reset(self, state: TSDFState, keep_static: bool = True) -> TSDFState:
        return self._reset(state, keep_static=keep_static)

    def clear_region(self, state: TSDFState, aabb_min, aabb_max) -> TSDFState:
        return self._clear_region(
            state,
            jnp.asarray(aabb_min, jnp.float32),
            jnp.asarray(aabb_max, jnp.float32),
        )

    # --- read-outs ------------------------------------------------------------
    def compute_esdf(
        self,
        state: TSDFState,
        label_keep: Optional[ArrayLike | Sequence[bool]] = None,
        keep_unlabeled: bool = True,
    ) -> ESDFWorldGeom:
        cfg = self.config
        grid = self._esdf_grid(state, *self._filter(label_keep, keep_unlabeled))
        return ESDFWorldGeom(
            grid=grid,
            origin=jnp.asarray(cfg.esdf_origin_xyz, jnp.float32),
            voxel_size=cfg.esdf_voxel,
        )

    def extract_mesh(
        self,
        state: TSDFState,
        max_triangles: int = 500_000,
        label_keep: Optional[ArrayLike | Sequence[bool]] = None,
        keep_unlabeled: bool = True,
    ) -> tuple[jax.Array, jax.Array]:
        lk, ku = self._filter(label_keep, keep_unlabeled)
        return self._mesh(
            state, max_triangles=max_triangles, label_keep=lk, keep_unlabeled=ku
        )

    def raycast_depth(
        self,
        state: TSDFState,
        intrinsics,
        world_T_camera,
        image_hw: tuple[int, int],
        *,
        max_steps: int = 256,
        label_keep: Optional[ArrayLike | Sequence[bool]] = None,
        keep_unlabeled: bool = True,
    ) -> tuple[jax.Array, jax.Array]:
        lk, ku = self._filter(label_keep, keep_unlabeled)
        return self._raycast(
            state,
            jnp.asarray(intrinsics, jnp.float32),
            jnp.asarray(world_T_camera, jnp.float32),
            image_hw=tuple(image_hw),
            max_steps=max_steps,
            label_keep=lk,
            keep_unlabeled=ku,
        )

    def surface_points(
        self,
        state: TSDFState,
        max_points: int = 200_000,
        label_keep: Optional[ArrayLike | Sequence[bool]] = None,
        keep_unlabeled: bool = True,
    ) -> tuple[jax.Array, jax.Array]:
        lk, ku = self._filter(label_keep, keep_unlabeled)
        return self._points(
            state, max_points=max_points, label_keep=lk, keep_unlabeled=ku
        )


def box_sdf(center, half_extents) -> Callable[[jax.Array], jax.Array]:
    """Signed distance to an axis-aligned box, for :meth:`TSDFMapper.stamp_static`."""
    c = jnp.asarray(center, jnp.float32)
    h = jnp.asarray(half_extents, jnp.float32)

    def fn(p):
        d = jnp.abs(p - c) - h
        return jnp.linalg.norm(jnp.maximum(d, 0.0), axis=-1) + jnp.minimum(
            d.max(-1), 0.0
        )

    return fn


def sphere_sdf(center, radius) -> Callable[[jax.Array], jax.Array]:
    """Signed distance to a sphere, for :meth:`TSDFMapper.stamp_static`."""
    c = jnp.asarray(center, jnp.float32)
    return lambda p: jnp.linalg.norm(p - c, axis=-1) - radius
