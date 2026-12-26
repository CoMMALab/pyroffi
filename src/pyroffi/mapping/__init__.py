"""Depth-camera TSDF mapping and TSDF -> ESDF, after cuRobo V2's block-sparse mapper.

See :class:`TSDFMapper`. The resulting :class:`pyroffi.collision.ESDFWorldGeom`
plugs into pyroffi's world collision, and :meth:`TSDFMapper.surface_points`
gives a point cloud for prrax.
"""

from ._mapper import TSDFMapper as TSDFMapper
from ._mapper import box_sdf as box_sdf
from ._mapper import sphere_sdf as sphere_sdf
from ._types import DepthObservation as DepthObservation
from ._types import SDF_INF as SDF_INF
from ._types import TSDFConfig as TSDFConfig
from ._types import TSDFState as TSDFState
