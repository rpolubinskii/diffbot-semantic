"""Import OneMap's mapping/vision modules without their heavy Navigator stack.

OneMap is research code with an eager import graph:

- ``mapping/__init__.py`` ends with ``from .navigator import Navigator``, which pulls
  YOLO-World (``inference``, pinning protobuf 3.20), MobileSAM, spock-config, and the
  planning package — none of which the service uses (Nav2 plans, the agent decides).
- ``mapping/feature_map.py`` does ``from config import MappingConf`` where ``config``
  is OneMap's spock-based package at the repo root.
- ``mapping/nav_goals/frontier.py`` logs to rerun unconditionally, so a recording
  must be initialized (spawn-less: no viewer unless configured).

We pre-seed ``sys.modules`` with stubs for the two offending modules before touching
``mapping``. Everything else (feature grid, frontier/cluster utilities, the SED CLIP
encoder) imports as-is from the pinned submodule.
"""

from __future__ import annotations

import logging
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class MappingConf:
    """Attribute-compatible stand-in for OneMap's spock MappingConf."""

    n_points: int
    size: float
    agent_radius: float
    blur_kernel_size: float
    obstacle_map_threshold: float
    fully_explored_threshold: float
    checked_map_threshold: float
    depth_factor: float
    gradient_factor: float
    optimal_object_distance: float
    optimal_object_factor: float
    obstacle_min: float
    obstacle_max: float
    filter_stairs: bool
    floor_level: float
    floor_threshold: float


class OneMapModules:
    """Handles to every OneMap symbol the backend uses."""

    def __init__(self, mapping: Any, clip_dense: Any, planning_cpp: Any, vis_utils: Any) -> None:
        self.OneMap = mapping.OneMap
        self.detect_frontiers = mapping.detect_frontiers
        self.get_frontier_midpoint = mapping.get_frontier_midpoint
        self.Frontier = mapping.Frontier
        self.cluster_high_similarity_regions = mapping.cluster_high_similarity_regions
        self.Cluster = mapping.Cluster
        self.ClipModel = clip_dense.ClipModel
        self.compute_reachable_area = planning_cpp.compute_reachable_area
        self.log_map_rerun = vis_utils.log_map_rerun


def import_onemap(onemap_root: Path, use_rerun: bool = False) -> OneMapModules:
    root = str(onemap_root)
    if root not in sys.path:
        sys.path.insert(0, root)

    if "config" not in sys.modules or not hasattr(sys.modules["config"], "MappingConf"):
        config_stub = types.ModuleType("config")
        config_stub.MappingConf = MappingConf
        sys.modules["config"] = config_stub

    if "mapping.navigator" not in sys.modules:
        navigator_stub = types.ModuleType("mapping.navigator")
        navigator_stub.Navigator = None
        sys.modules["mapping.navigator"] = navigator_stub

    import rerun as rr

    try:
        rr.init("diffbot-semantic-onemap", spawn=use_rerun)
    except Exception as exc:  # viewer binary missing / headless host — viz is never fatal
        logging.getLogger("diffbot_semantic.onemap").warning(
            "rerun viewer unavailable (%s); continuing without visualization", exc
        )
        rr.init("diffbot-semantic-onemap", spawn=False)

    import mapping
    import planning_utils_cpp
    from onemap_utils import vis_utils
    from vision_models import clip_dense

    return OneMapModules(mapping, clip_dense, planning_utils_cpp, vis_utils)
