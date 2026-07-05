"""Map persistence for the OneMap backend.

OneMap has no save/load of its own; we snapshot the continuous tensors and rebuild
the derived boolean maps from them on load (mirroring how fuse_maps derives them).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("diffbot_semantic.onemap")

FORMAT_VERSION = 1


def save_map(path: Path, one_map: Any, frames_processed: int) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": FORMAT_VERSION,
        "n_points": one_map.n_cells,
        "size_m": one_map.size,
        "feature_dim": one_map.feature_dim,
        "frames_processed": frames_processed,
        "agent_height_0": one_map.agent_height_0,
        "feature_map": one_map.feature_map,
        "confidence_map": one_map.confidence_map,
        "checked_conf_map": one_map.checked_conf_map,
        "obstacle_map": one_map.obstacle_map,
        "navigable_map": one_map.navigable_map,
        "occluded_map": one_map.occluded_map,
        "fully_explored_map": one_map.fully_explored_map,
        "checked_map": one_map.checked_map,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    LOGGER.info("onemap map saved to %s (%d frames)", path, frames_processed)


def load_map(path: Path, one_map: Any) -> int:
    """Restore a snapshot into one_map; returns the persisted frame count.

    A grid-geometry mismatch never reinterprets data — it logs and starts fresh.
    """
    import torch

    payload = torch.load(path, map_location=one_map.map_device, weights_only=False)
    expected = (one_map.n_cells, float(one_map.size), one_map.feature_dim)
    actual = (payload.get("n_points"), float(payload.get("size_m", -1)), payload.get("feature_dim"))
    if payload.get("version") != FORMAT_VERSION or expected != actual:
        LOGGER.error(
            "onemap map %s is incompatible (version=%s grid=%s, expected grid=%s); starting fresh",
            path, payload.get("version"), actual, expected,
        )
        return 0

    one_map.feature_map = payload["feature_map"].to(one_map.map_device)
    one_map.confidence_map = payload["confidence_map"].to(one_map.map_device)
    one_map.checked_conf_map = payload["checked_conf_map"].to(one_map.map_device)
    one_map.obstacle_map = payload["obstacle_map"]
    one_map.navigable_map = payload["navigable_map"]
    one_map.occluded_map = payload["occluded_map"]
    one_map.fully_explored_map = payload["fully_explored_map"]
    one_map.checked_map = payload["checked_map"]
    one_map.agent_height_0 = payload.get("agent_height_0")
    frames = int(payload.get("frames_processed", 0))
    LOGGER.info("onemap map preloaded from %s (%d frames)", path, frames)
    return frames
