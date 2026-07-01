from __future__ import annotations

import logging
import os
import threading
import time
from datetime import datetime, timezone

import numpy as np

from diffbot_semantic.backend.base import BackendStatus, MatchResult, SemanticBackend
from diffbot_semantic.config import SemanticConfig

LOGGER = logging.getLogger("diffbot_semantic.dualmap")

# Pose feed is considered live if a synced frame arrived within this window.
POSE_FEED_TIMEOUT_S = 5.0

# Local-map objects seen fewer times than this are transient noise, not worth
# surfacing as provisional matches (real objects accrue observations quickly).
PROVISIONAL_MIN_OBSERVED = 3


class DualMapBackend(SemanticBackend):
    """Embeds DualMap in-process: owns the `Dualmap` map + its ROS2 ingestion node.

    DualMap is research code run from its repo root (CWD-relative `config/`, `model/`,
    `output/`) with the repo on PYTHONPATH. All heavy/ROS imports are deferred to
    `start()` so this module imports cleanly in GPU-less environments (e.g. tests).
    Requires Python 3.12 + a sourced ROS 2 (for rclpy) + CUDA on this host.
    """

    name = "dualmap"

    def __init__(self, config: SemanticConfig) -> None:
        if config.dualmap is None:
            raise ValueError("DualMapBackend requires a [dualmap] config section")
        self._config = config
        self._dm = config.dualmap
        self._runner = None          # RunnerROS2
        self._dualmap = None         # dualmap.core.Dualmap
        self._class_names: list[str] = []
        self._spin_thread: threading.Thread | None = None
        self._stop = threading.Event()

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        import rclpy
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra

        from applications.utils.runner_ros2 import RunnerROS2

        root = str(self._dm.dualmap_root)
        # DualMap resolves config/model/output paths relative to its repo root.
        os.chdir(root)

        overrides = [
            f"ros_stream_config_path={self._dm.ros_stream_config_path}",
            # The diffbot export feed (/dualmap/*) is compressed RGB-D.
            "use_compressed_topic=true",
            f"use_fastsam={'true' if self._dm.use_fastsam else 'false'}",
            f"use_rerun={'true' if self._dm.use_rerun else 'false'}",
            f"use_rviz={'true' if self._dm.publish_viz else 'false'}",
            # Our map-frame floor is z=0 (ROS base_footprint on the ground); override
            # DualMap's demo default (-1.2) so the 2D semantic viz clouds sit on the floor.
            "floor_height=0.0",
            # The service owns the lifecycle; don't let DualMap end on an idle gap.
            "use_end_process=false",
        ]
        if self._dm.preload_map_path:
            overrides += ["preload_global_map=true", f"preload_path={self._dm.preload_map_path}"]
        if self._dm.save_map_path:
            overrides.append("save_global_map=true")

        GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=os.path.join(root, "config"), version_base=None):
            cfg = compose(config_name=self._dm.config_name, overrides=overrides)

        # DualMap's ROSPublisher uses generic topic names (/odom, /global_path, ...)
        # that collide with the robot's on a shared ROS domain — notably it publishes
        # a map-frame /odom that RTAB-Map subscribes to, corrupting its SLAM input.
        # Namespace every DualMap output under /dualmap_viz/* so it can never collide.
        remap_args = ["--ros-args"]
        for topic in (
            "/odom", "/global_path", "/local_path", "/action_path",
            "/annotated_image", "/fastsam_image", "/fastsam_image_after",
            "/local_map/rgb", "/local_map/semantic", "/global_map/rgb", "/global_map/semantic",
        ):
            remap_args += ["-r", f"{topic}:=/dualmap_viz{topic}"]
        rclpy.init(args=remap_args)
        self._runner = RunnerROS2(cfg)            # constructs Dualmap internally
        self._dualmap = self._runner.dualmap
        self._class_names = list(self._dualmap.detector.obj_classes.get_classes_arr())

        self._spin_thread = threading.Thread(target=self._spin, name="dualmap-rclpy", daemon=True)
        self._spin_thread.start()
        LOGGER.info(
            "DualMapBackend started: %d classes, map_frame=%s",
            len(self._class_names), self._config.map_frame,
        )

    def _spin(self) -> None:
        import rclpy

        while rclpy.ok() and not self._stop.is_set() and not self._runner.shutdown_requested:
            rclpy.spin_once(self._runner, timeout_sec=0.1)

    def stop(self) -> None:
        import rclpy

        self._stop.set()
        if self._spin_thread is not None:
            self._spin_thread.join(timeout=5)
        try:
            if self._dualmap is not None and self._dm.save_map_path:
                self._dualmap.end_process()
        finally:
            if self._runner is not None:
                self._runner.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()

    # -- queries -----------------------------------------------------------

    def find(self, query: str, top_k: int, min_confidence: float, include_provisional: bool = False) -> list[MatchResult]:
        if self._dualmap is None:
            return []
        feat = self._dualmap.convert_inquiry_to_feat(query)
        feat_np = feat.detach().cpu().numpy().astype(np.float32).reshape(-1)

        candidates = [(obj, False) for obj in self._snapshot()]
        if include_provisional:
            candidates += [(obj, True) for obj in self._local_snapshot()]

        results: list[MatchResult] = []
        for obj, provisional in candidates:
            raw = self._score(feat_np, obj)
            confidence = self._normalize(raw)
            if confidence < min_confidence:
                continue
            results.append(self._to_match(obj, confidence, raw, provisional=provisional))
        results.sort(key=lambda match: match.confidence, reverse=True)
        return results[:top_k]

    def list_objects(self, limit: int, include_provisional: bool = False) -> tuple[list[MatchResult], int]:
        promoted = self._snapshot()
        matches = [self._to_match(obj, confidence=1.0, raw=None) for obj in promoted]
        total = len(promoted)
        if include_provisional:
            provisional = self._local_snapshot()
            matches += [self._to_match(obj, confidence=1.0, raw=None, provisional=True) for obj in provisional]
            total += len(provisional)
        return matches[:limit], total

    def describe_near(self, x: float, y: float, radius: float, limit: int) -> list[MatchResult]:
        nearby: list[tuple[float, MatchResult]] = []
        for obj in self._snapshot():
            centroid = _centroid(obj)
            if centroid is None:
                continue
            distance = float(np.hypot(centroid[0] - x, centroid[1] - y))
            if distance <= radius:
                match = self._to_match(obj, confidence=1.0, raw=None)
                match.metadata["distance_m"] = f"{distance:.3f}"
                nearby.append((distance, match))
        nearby.sort(key=lambda item: item[0])
        return [match for _, match in nearby[:limit]]

    def status(self) -> BackendStatus:
        ready = self._dualmap is not None
        objects = len(self._snapshot()) if ready else 0
        last_msg = getattr(self._runner, "last_message_time", None) if ready else None
        age = (time.time() - last_msg) if last_msg else -1.0
        return BackendStatus(
            ready=ready,
            backend=self.name,
            map_frame=self._config.map_frame,
            frames_processed=self._dualmap.get_keyframe_idx() if ready else 0,
            objects_tracked=objects,
            last_update_age_s=age,
            pose_feed_live=bool(last_msg) and age >= 0 and age < POSE_FEED_TIMEOUT_S,
            detail="dualmap embedded; querying global (abstract) map",
        )

    # -- internals ---------------------------------------------------------

    def _snapshot(self) -> list:
        # Best-effort copy of the live anchor list. DualMap replaces object
        # attributes wholesale on update, so a slightly stale read is acceptable
        # (the contract surfaces staleness via last_seen / status).
        if self._dualmap is None:
            return []
        return list(self._dualmap.global_map_manager.global_map)

    def _local_snapshot(self) -> list:
        # Local/concrete-map objects that DualMap has not (yet, or ever) promoted to
        # the global map — many never will (e.g. high-mobility items). Skip transient
        # detections; the survivors are the "seen but un-validated" objects.
        if self._dualmap is None:
            return []
        local = list(self._dualmap.local_map_manager.local_map)
        return [obj for obj in local if int(getattr(obj, "observed_num", 0)) >= PROVISIONAL_MIN_OBSERVED]

    def _score(self, feat: np.ndarray, obj) -> float:
        # Anchor similarity, plus the best of the anchor's volatile (related) features.
        scores = [float(feat @ np.asarray(obj.clip_ft, dtype=np.float32).reshape(-1))]
        for related in getattr(obj, "related_objs", []) or []:
            related = np.asarray(related, dtype=np.float32).reshape(-1)
            if related.shape == feat.shape:
                scores.append(float(feat @ related))
        return max(scores) if scores else 0.0

    def _normalize(self, raw: float) -> float:
        low, high = self._dm.similarity_low, self._dm.similarity_high
        return float(np.clip((raw - low) / (high - low), 0.0, 1.0))

    def _to_match(self, obj, confidence: float, raw: float | None, provisional: bool = False) -> MatchResult:
        centroid = _centroid(obj)
        metadata: dict[str, str] = {"state": "provisional" if provisional else "promoted"}
        if raw is not None:
            metadata["raw_similarity"] = f"{raw:.4f}"
        if centroid is not None:
            metadata["z"] = f"{centroid[2]:.3f}"
        if provisional:
            # Lifecycle detail so the caller can see why it hasn't been promoted
            # (is_low_mobility=False -> destined for deletion, not the global map).
            metadata["status"] = _status_name(getattr(obj, "status", None))
            metadata["is_low_mobility"] = str(bool(getattr(obj, "is_low_mobility", False)))
            metadata["observed_num"] = str(int(getattr(obj, "observed_num", 0)))
        return MatchResult(
            label=self._label(obj),
            confidence=round(confidence, 4),
            x=float(centroid[0]) if centroid is not None else 0.0,
            y=float(centroid[1]) if centroid is not None else 0.0,
            last_seen=datetime.now(timezone.utc),
            backend=self.name,
            metadata=metadata,
        )

    def _label(self, obj) -> str:
        class_id = getattr(obj, "class_id", None)
        if class_id is not None and 0 <= class_id < len(self._class_names):
            return self._class_names[class_id]
        return "object"


def _centroid(obj) -> np.ndarray | None:
    points = np.asarray(obj.pcd.points)
    if points.size == 0:
        return None
    return points.mean(axis=0)


def _status_name(status) -> str:
    # DualMap's LocalObjStatus is an Enum; expose its short name (e.g. "UPDATING").
    if status is None:
        return "unknown"
    return getattr(status, "name", str(status))
