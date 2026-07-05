from __future__ import annotations

import logging
import math
import threading
import time
from datetime import datetime, timezone

import numpy as np

from diffbot_semantic.backend.base import BackendStatus, FrontierSuggestion, MatchResult, SemanticBackend
from diffbot_semantic.backend.onemap import persistence
from diffbot_semantic.config import SemanticConfig

LOGGER = logging.getLogger("diffbot_semantic.onemap")

POSE_FEED_TIMEOUT_S = 5.0
FEATURE_DIM = 768  # SED convnext_large_d_320 dense features
TEXT_CACHE_MAX = 128
VIZ_FRAME_INTERVAL = 10  # rerun map refresh cadence during ingest
# Similarity clusters smaller than this are depth-noise speckles, not objects
# (live data: real objects cluster at 7-16 cells, noise at 2-3).
MIN_PEAK_CELLS = 4


class OneMapBackend(SemanticBackend):
    """Embeds OneMap's dense CLIP-feature grid in-process (never its Navigator).

    Ingests the /semantic/* compressed RGB-D + map-frame odom feed on a worker
    thread; queries compute a similarity heatmap per call (stateless, unlike
    Navigator's single-query cache). find() has no object inventory to draw on —
    list_objects/describe_near are honestly empty; exploration comes from
    suggest_frontier(). Heavy/ROS imports are deferred to start() so the module
    imports cleanly in GPU-less environments.
    """

    name = "onemap"

    def __init__(self, config: SemanticConfig) -> None:
        if config.onemap is None:
            raise ValueError("OneMapBackend requires an [onemap] config section")
        self._config = config
        self._om = config.onemap
        self._modules = None
        self._one_map = None
        self._model = None
        self._node = None
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._spin_thread: threading.Thread | None = None
        self._worker_thread: threading.Thread | None = None
        self._text_cache: dict[str, object] = {}
        self._frames_processed = 0
        self._last_update_time: float | None = None
        self._last_robot_xy: tuple[float, float] | None = None
        self._last_save_time = time.monotonic()

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        import rclpy

        from diffbot_semantic.backend.onemap.ingest import OneMapIngestNode
        from diffbot_semantic.backend.onemap.shim import MappingConf, import_onemap

        self._modules = import_onemap(self._om.onemap_root, use_rerun=self._om.use_rerun)
        mapping_conf = MappingConf(
            n_points=self._om.n_points,
            size=self._om.size_m,
            agent_radius=self._om.agent_radius,
            blur_kernel_size=self._om.blur_kernel_size,
            obstacle_map_threshold=self._om.obstacle_map_threshold,
            fully_explored_threshold=self._om.fully_explored_threshold,
            checked_map_threshold=self._om.checked_map_threshold,
            depth_factor=self._om.depth_factor,
            gradient_factor=self._om.gradient_factor,
            optimal_object_distance=self._om.optimal_object_distance,
            optimal_object_factor=self._om.optimal_object_factor,
            obstacle_min=self._om.obstacle_min,
            obstacle_max=self._om.obstacle_max,
            filter_stairs=self._om.filter_stairs,
            floor_level=self._om.floor_level,
            floor_threshold=self._om.floor_threshold,
        )
        self._one_map = self._modules.OneMap(FEATURE_DIM, mapping_conf, map_device="cpu")
        if self._om.preload_map_path and self._om.preload_map_path.exists():
            self._frames_processed = persistence.load_map(self._om.preload_map_path, self._one_map)
        self._model = self._modules.ClipModel(str(self._om.clip_checkpoint_path))

        rclpy.init()
        self._node = OneMapIngestNode(self._om.topic_prefix)
        self._spin_thread = threading.Thread(target=self._spin, name="onemap-rclpy", daemon=True)
        self._spin_thread.start()
        self._worker_thread = threading.Thread(target=self._worker, name="onemap-mapper", daemon=True)
        self._worker_thread.start()
        LOGGER.info(
            "OneMapBackend started: %dx%d grid, %.2f m cells, topics %s/*",
            self._om.n_points, self._om.n_points, self._one_map.cell_size, self._om.topic_prefix,
        )

    def _spin(self) -> None:
        import rclpy

        while rclpy.ok() and not self._stop.is_set():
            rclpy.spin_once(self._node.node, timeout_sec=0.1)

    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                self._process_one_frame()
            except Exception:
                LOGGER.exception("onemap frame processing failed; continuing")
                time.sleep(0.5)

    def _process_one_frame(self) -> None:
        frame = self._node.take_frame(timeout=0.5)
        if not self._one_map.camera_initialized:
            matrix = self._node.camera_matrix
            if matrix is None:
                return
            self._one_map.set_camera_matrix(matrix)
            LOGGER.info("onemap camera intrinsics set: fx=%.1f fy=%.1f", matrix[0, 0], matrix[1, 1])
        if frame is None:
            return
        rgb, depth, transform = frame
        # Depth 0 is "no reading" for OneMap's projection; clamp unreliable far
        # readings (notably phantom through-window surfaces) to that.
        depth[depth > self._om.max_depth_m] = 0.0
        features = self._model.get_image_features(rgb.transpose(2, 0, 1)).squeeze(0)
        with self._lock:
            self._one_map.update(features, depth, transform.astype(np.float32))
            self._frames_processed += 1
            self._last_update_time = time.time()
            self._last_robot_xy = (float(transform[0, 3]), float(transform[1, 3]))
            if self._om.use_rerun and self._frames_processed % VIZ_FRAME_INTERVAL == 0:
                self._log_ingest_viz(rgb)
        if (
            self._om.save_map_path
            and self._om.autosave_interval_s > 0
            and time.monotonic() - self._last_save_time >= self._om.autosave_interval_s
        ):
            with self._lock:
                persistence.save_map(self._om.save_map_path, self._one_map, self._frames_processed)
            self._last_save_time = time.monotonic()

    def stop(self) -> None:
        import rclpy

        self._stop.set()
        for thread in (self._worker_thread, self._spin_thread):
            if thread is not None:
                thread.join(timeout=5)
        try:
            if self._one_map is not None and self._om.save_map_path:
                with self._lock:
                    persistence.save_map(self._om.save_map_path, self._one_map, self._frames_processed)
        finally:
            if self._node is not None:
                self._node.destroy()
            if rclpy.ok():
                rclpy.shutdown()

    # -- queries -----------------------------------------------------------

    def find(self, query: str, top_k: int, min_confidence: float, validated_only: bool = False) -> list[MatchResult]:
        if self._one_map is None or not query.strip():
            return []
        with self._lock:
            similarity = self._similarity_map(query)
            observed = (self._one_map.confidence_map > 0).cpu().numpy()
            fully_explored = self._one_map.fully_explored_map.copy()
        clusters = self._clusters(similarity, observed)
        self._log_query_viz(query, similarity, observed)
        self._log_points_viz(
            "map/find_peaks",
            [(int(c.center[0]), int(c.center[1])) for c in clusters],
            (255, 0, 255),
        )

        last_seen = (
            datetime.fromtimestamp(self._last_update_time, tz=timezone.utc) if self._last_update_time else None
        )
        results: list[MatchResult] = []
        for cluster in clusters:
            raw = float(similarity[int(cluster.center[0]), int(cluster.center[1])])
            confidence = self._normalize(raw)
            if confidence < min_confidence:
                continue
            px, py = self._cluster_position(cluster, similarity)
            explored = bool(fully_explored[px, py])
            if validated_only and not explored:
                continue
            x, y = self._one_map.px_to_metric(px, py)
            results.append(
                MatchResult(
                    label=query,
                    confidence=round(confidence, 4),
                    x=float(x),
                    y=float(y),
                    last_seen=last_seen,
                    backend=self.name,
                    metadata={
                        "kind": "heatmap_peak",
                        "state": "observed" if explored else "provisional",
                        "raw_similarity": f"{raw:.4f}",
                        "cluster_cells": str(len(cluster.points)),
                    },
                )
            )
        results.sort(key=lambda match: match.confidence, reverse=True)
        return results[:top_k]

    def list_objects(self, limit: int, validated_only: bool = False) -> tuple[list[MatchResult], int]:
        return [], 0

    def describe_near(self, x: float, y: float, radius: float, limit: int) -> list[MatchResult]:
        return []

    def suggest_frontier(self, query: str, max_alternatives: int) -> tuple[list[FrontierSuggestion], bool, str]:
        if self._one_map is None:
            return [], False, "onemap backend not started"
        with self._lock:
            observed = (self._one_map.confidence_map > 0).cpu().numpy()
            navigable = self._one_map.navigable_map.copy()
            fully_explored = self._one_map.fully_explored_map.copy()
            if query.strip():
                similarity = self._similarity_map(query)
            else:
                similarity = np.zeros_like(observed, dtype=np.float32)
        if not observed.any():
            return [], False, "map is empty (no frames ingested yet)"

        adjusted = similarity.astype(np.float32) + 1.0  # strictly positive scores
        suggestions = self._frontier_suggestions(navigable, observed, adjusted)
        suggestions += self._poi_suggestions(similarity, observed, fully_explored, adjusted)
        self._log_query_viz(query, similarity, observed)
        self._log_points_viz(
            "map/suggestions/frontiers",
            [self._one_map.metric_to_px(s.x, s.y) for s in suggestions if s.kind == "frontier"],
            (0, 160, 255),
        )
        self._log_points_viz(
            "map/suggestions/pois",
            [self._one_map.metric_to_px(s.x, s.y) for s in suggestions if s.kind == "poi"],
            (255, 200, 0),
        )
        if not suggestions:
            return [], True, "no frontiers or unchecked points of interest remain — exploration complete"

        for kind in ("frontier", "poi"):
            kind_scores = [s.score for s in suggestions if s.kind == kind]
            top = max(kind_scores) if kind_scores else 0.0
            for suggestion in suggestions:
                if suggestion.kind == kind:
                    suggestion.metadata["raw_score"] = f"{suggestion.score:.4f}"
                    suggestion.score = round(suggestion.score / top, 4) if top > 0 else 0.0
        suggestions.sort(key=lambda s: s.score, reverse=True)
        suggestions = suggestions[: max(1, max_alternatives)]
        for suggestion in suggestions:
            suggestion.rationale = self._rationale(suggestion, query)
        return suggestions, False, ""

    def status(self) -> BackendStatus:
        ready = (
            self._one_map is not None and self._model is not None and self._one_map.camera_initialized
        )
        age = (time.time() - self._last_update_time) if self._last_update_time else -1.0
        last_frame = self._node.last_frame_time if self._node is not None else None
        feed_age = (time.time() - last_frame) if last_frame else -1.0
        explored_pct = 0.0
        observed_cells = 0
        if self._one_map is not None:
            with self._lock:
                observed_cells = int((self._one_map.confidence_map > 0).sum().item())
                explored_pct = 100.0 * observed_cells / self._one_map.confidence_map.numel()
        return BackendStatus(
            ready=ready,
            backend=self.name,
            map_frame=self._config.map_frame,
            frames_processed=self._frames_processed,
            objects_tracked=0,
            last_update_age_s=age,
            pose_feed_live=bool(last_frame) and 0 <= feed_age < POSE_FEED_TIMEOUT_S,
            detail=(
                "onemap: dense query-driven map — use find(); list_objects/describe_near are "
                f"intentionally empty (no object inventory); observed_cells={observed_cells} "
                f"({explored_pct:.1f}% of grid)"
            ),
        )

    # -- internals ---------------------------------------------------------

    def _similarity_map(self, query: str) -> np.ndarray:
        """Cosine of every observed cell's feature against the query embedding. Caller holds the lock."""
        text = self._text_features(query)
        map_features = self._one_map.feature_map.permute(2, 0, 1).unsqueeze(0)  # (1, F, X, Y)
        similarity = self._model.compute_similarity(map_features, text.to(self._one_map.map_device))
        return similarity[0].cpu().numpy()

    def _text_features(self, query: str):
        cached = self._text_cache.get(query)
        if cached is None:
            if len(self._text_cache) >= TEXT_CACHE_MAX:
                self._text_cache.clear()
            cached = self._model.get_text_features([f"a {query}"])
            self._text_cache[query] = cached
        return cached

    def _clusters(self, similarity: np.ndarray, mask: np.ndarray) -> list:
        # Grow clusters only over cells above the calibrated "present" floor.
        # Region-growing over the full observed map floods flat similarity
        # landscapes into multi-m^2 blobs whose centroid lands inside furniture,
        # leaving no reachable standoff ring around the reported position.
        mask = mask & (similarity >= self._om.similarity_low)
        if not mask.any():
            return []
        spread = similarity.max() - similarity.min()
        if spread <= 0:
            return []
        normalized = (similarity - similarity.min()) / spread
        clusters = self._modules.cluster_high_similarity_regions(normalized, mask)
        if not isinstance(clusters, list):
            return []
        return [cluster for cluster in clusters if len(cluster.points) >= MIN_PEAK_CELLS]

    def _frontier_suggestions(
        self, navigable: np.ndarray, observed: np.ndarray, adjusted: np.ndarray
    ) -> list[FrontierSuggestion]:
        """Frontiers on the observed/never-seen boundary, scored by nearby query similarity.

        Unlike Navigator we treat *observed* (not fully-explored) space as explored:
        at our keyframe rate the fully-explored mask is fragmented into dozens of
        blobs whose contours hug obstacles, which detect_frontiers filters to nothing.
        """
        area_thresh = int((self._one_map.n_cells / self._one_map.size) ** 2)
        # detect_frontiers mutates its map arguments — always pass fresh copies.
        frontiers, _unexplored, _contour = self._modules.detect_frontiers(
            navigable.astype(np.uint8), observed.astype(np.uint8), observed, area_thresh
        )
        frontier_depth = int(self._om.frontier_depth_m / self._one_map.cell_size)
        suggestions = []
        for frontier in frontiers:
            frontier = frontier[:, :, ::-1]  # cv2 contours are (col,row); grid indexing is (row,col)
            midpoint = self._modules.get_frontier_midpoint(frontier)
            px, py = self._snap_to_mask(int(round(midpoint[0])), int(round(midpoint[1])), observed)
            score, _visited, _best, _area = self._modules.compute_reachable_area(
                (px, py), observed, adjusted, frontier_depth
            )
            x, y = self._one_map.px_to_metric(px, py)
            suggestions.append(
                FrontierSuggestion(
                    x=float(x), y=float(y), yaw=self._bearing_to(x, y),
                    score=float(score), kind="frontier", rationale="",
                    metadata={"frontier_cells": str(len(frontier))},
                )
            )
        return suggestions

    def _cluster_position(self, cluster, similarity: np.ndarray) -> tuple[int, int]:
        """Similarity-weighted centroid of the cluster, not its max cell.

        Region-growing smears clusters along walls (a TV blob can span the whole
        wall unit) and the max cell may sit at the blob's edge — the centroid,
        weighted by how far each cell rises above the cluster floor, lands on the
        object itself.
        """
        points = np.asarray(cluster.points)
        values = similarity[points[:, 0], points[:, 1]].astype(np.float64)
        weights = values - values.min() + 1e-9
        centroid = np.average(points, axis=0, weights=weights)
        return int(round(centroid[0])), int(round(centroid[1]))

    def _snap_to_mask(self, px: int, py: int, mask: np.ndarray, radius: int = 3) -> tuple[int, int]:
        """Contour midpoints can round onto a never-seen cell; snap to the nearest seen one."""
        px = int(np.clip(px, 0, mask.shape[0] - 1))
        py = int(np.clip(py, 0, mask.shape[1] - 1))
        if mask[px, py]:
            return px, py
        window = mask[
            max(0, px - radius): px + radius + 1,
            max(0, py - radius): py + radius + 1,
        ]
        hits = np.argwhere(window)
        if hits.size == 0:
            return px, py
        offsets = hits + [max(0, px - radius), max(0, py - radius)]
        nearest = offsets[np.argmin(((offsets - [px, py]) ** 2).sum(axis=1))]
        return int(nearest[0]), int(nearest[1])

    def _poi_suggestions(
        self,
        similarity: np.ndarray,
        observed: np.ndarray,
        fully_explored: np.ndarray,
        adjusted: np.ndarray,
    ) -> list[FrontierSuggestion]:
        """High-similarity peaks seen only at low confidence — worth a closer look.

        Peaks in fully-explored cells are find() answers, not exploration targets,
        and Navigator's checked_map is per-query episode state we don't keep — the
        agent's own loop decides what it has already inspected.
        """
        suggestions = []
        for cluster in self._clusters(similarity, observed):
            px, py = self._cluster_position(cluster, similarity)
            if fully_explored[px, py]:
                continue
            cluster.compute_score(adjusted)
            x, y = self._one_map.px_to_metric(px, py)
            suggestions.append(
                FrontierSuggestion(
                    x=float(x), y=float(y), yaw=self._bearing_to(x, y),
                    score=float(cluster.get_score()), kind="poi", rationale="",
                    metadata={"raw_similarity": f"{float(similarity[px, py]):.4f}"},
                )
            )
        return suggestions

    # -- rerun viz (all no-ops unless [onemap].use_rerun) --------------------

    def _log_ingest_viz(self, rgb: np.ndarray) -> None:
        import rerun as rr

        rr.log("camera/rgb", rr.Image(rgb).compress(jpeg_quality=50))
        self._modules.log_map_rerun(self._one_map.confidence_map.numpy(), "map/confidence")
        self._modules.log_map_rerun(self._one_map.obstacle_map.numpy(), "map/obstacles")
        self._modules.log_map_rerun(
            self._one_map.navigable_map.astype(np.float32), "map/navigable"
        )
        if self._last_robot_xy is not None:
            px, py = self._one_map.metric_to_px(*self._last_robot_xy)
            rr.log("map/robot", rr.Points2D([[py, px]], colors=[[0, 255, 0]], radii=[3.0]))

    def _log_query_viz(self, query: str, similarity: np.ndarray, observed: np.ndarray) -> None:
        if not self._om.use_rerun:
            return
        import rerun as rr

        self._modules.log_map_rerun(similarity * observed, "map/similarity")
        rr.log("map/query", rr.TextLog(f"query: {query or '<coverage>'}"))

    def _log_points_viz(self, path: str, cells: list[tuple[int, int]], color: tuple[int, int, int]) -> None:
        if not self._om.use_rerun or not cells:
            return
        import rerun as rr

        # Image space is (x=col, y=row); grid cells are (row, col).
        rr.log(path, rr.Points2D([[py, px] for px, py in cells], colors=[list(color)], radii=[2.0] * len(cells)))

    def _bearing_to(self, x: float, y: float) -> float:
        if self._last_robot_xy is None:
            return 0.0
        return math.atan2(y - self._last_robot_xy[1], x - self._last_robot_xy[0])

    def _rationale(self, suggestion: FrontierSuggestion, query: str) -> str:
        parts = []
        if suggestion.kind == "frontier":
            parts.append("edge of explored space")
        else:
            parts.append("high-similarity spot seen only at low confidence")
        if query.strip():
            parts.append(f"scored against '{query}'")
        if self._last_robot_xy is not None:
            distance = math.hypot(
                suggestion.x - self._last_robot_xy[0], suggestion.y - self._last_robot_xy[1]
            )
            parts.append(f"{distance:.1f} m away")
            suggestion.metadata["distance_m"] = f"{distance:.2f}"
        return "; ".join(parts)

    def _normalize(self, raw: float) -> float:
        low, high = self._om.similarity_low, self._om.similarity_high
        return float(np.clip((raw - low) / (high - low), 0.0, 1.0))
