from __future__ import annotations

import math
from datetime import datetime, timezone

from diffbot_semantic.backend.base import BackendStatus, FrontierSuggestion, MatchResult, SemanticBackend


class _FakeObject:
    def __init__(
        self, label: str, x: float, y: float, z: float, aliases: tuple[str, ...], provisional: bool = False
    ) -> None:
        self.label = label
        self.x = x
        self.y = y
        self.z = z
        self.provisional = provisional
        self.tokens = frozenset(_tokenize(label) | set(aliases))


def _tokenize(text: str) -> set[str]:
    return {token for token in text.lower().replace("_", " ").split() if token}


# Small deterministic apartment so the whole contract (and the diffbot-mcp tools)
# can be exercised end-to-end with no GPU, ROS, or DualMap process. The two
# provisional objects mirror DualMap's local map: seen but never promoted (a
# high-mobility plant, a movable bin) — hidden by default, shown when asked.
_OBJECTS = (
    _FakeObject("couch", 2.4, -1.1, 0.45, ("sofa", "settee")),
    _FakeObject("tv", 3.1, -1.8, 1.0, ("television", "screen")),
    _FakeObject("coffee_table", 2.0, -0.8, 0.4, ("table",)),
    _FakeObject("refrigerator", -1.5, 2.2, 1.1, ("fridge", "kitchen")),
    _FakeObject("dining_table", -0.6, 2.6, 0.75, ("table", "kitchen")),
    _FakeObject("bed", -3.2, -2.4, 0.55, ("bedroom",)),
    _FakeObject("desk", -3.0, 0.4, 0.75, ("office", "table")),
    _FakeObject("potted_plant", 1.2, 1.9, 0.3, ("plant", "flower"), provisional=True),
    _FakeObject("trash_can", 0.2, 2.9, 0.5, ("trash", "bin", "garbage"), provisional=True),
)


class FakeBackend(SemanticBackend):
    """Deterministic in-memory backend for contract tests and bring-up."""

    name = "fake"

    def __init__(self, map_frame: str = "map") -> None:
        self._map_frame = map_frame
        self._objects = _OBJECTS

    def find(self, query: str, top_k: int, min_confidence: float, validated_only: bool = False) -> list[MatchResult]:
        query_tokens = _tokenize(query)
        scored: list[tuple[float, _FakeObject]] = []
        for obj in self._objects:
            if obj.provisional and validated_only:
                continue
            confidence = _score(query_tokens, obj.tokens)
            if confidence >= min_confidence and confidence > 0:
                scored.append((confidence, obj))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [self._match(obj, confidence) for confidence, obj in scored[:top_k]]

    def list_objects(self, limit: int, validated_only: bool = False) -> tuple[list[MatchResult], int]:
        visible = [obj for obj in self._objects if not validated_only or not obj.provisional]
        return [self._match(obj, 1.0) for obj in visible[:limit]], len(visible)

    def describe_near(self, x: float, y: float, radius: float, limit: int) -> list[MatchResult]:
        nearby: list[tuple[float, _FakeObject]] = []
        for obj in self._objects:
            if obj.provisional:
                continue
            distance = math.hypot(obj.x - x, obj.y - y)
            if distance <= radius:
                nearby.append((distance, obj))
        nearby.sort(key=lambda item: item[0])
        results = []
        for distance, obj in nearby[:limit]:
            match = self._match(obj, 1.0)
            match.metadata["distance_m"] = f"{distance:.3f}"
            results.append(match)
        return results

    def status(self) -> BackendStatus:
        return BackendStatus(
            ready=True,
            backend=self.name,
            map_frame=self._map_frame,
            frames_processed=0,
            objects_tracked=len(self._objects),
            last_update_age_s=0.0,
            pose_feed_live=True,
            detail="fake backend; static apartment fixture",
        )

    def suggest_frontier(self, query: str, max_alternatives: int) -> tuple[list[FrontierSuggestion], bool, str]:
        # Deterministic canned suggestions so the gRPC->MCP exploration path is
        # testable with no GPU/ROS. The "hallway" frontier is stable; the poi moves
        # with the query so callers can see the query is threaded through.
        suggestions = [
            FrontierSuggestion(
                x=4.0, y=0.5, yaw=0.12, score=1.0, kind="frontier",
                rationale=f"edge of explored space; scored against '{query}'" if query else "edge of explored space",
                metadata={"distance_m": "4.03", "raw_score": "812.5"},
            ),
            FrontierSuggestion(
                x=-2.0, y=3.0, yaw=2.16, score=0.6, kind="poi",
                rationale="high-similarity region not yet checked",
                metadata={"distance_m": "3.61", "raw_similarity": "0.21"},
            ),
        ]
        return suggestions[: max(1, max_alternatives)], False, ""

    def _match(self, obj: _FakeObject, confidence: float) -> MatchResult:
        metadata = {"z": f"{obj.z:.3f}", "state": "provisional" if obj.provisional else "promoted"}
        if obj.provisional:
            metadata |= {"status": "UPDATING", "is_low_mobility": "False", "observed_num": "6"}
        return MatchResult(
            label=obj.label,
            confidence=round(confidence, 4),
            x=obj.x,
            y=obj.y,
            last_seen=datetime.now(timezone.utc),
            backend=self.name,
            metadata=metadata,
        )


def _score(query_tokens: set[str], object_tokens: frozenset[str]) -> float:
    if not query_tokens:
        return 0.0
    overlap = query_tokens & object_tokens
    if not overlap:
        return 0.0
    # Fraction of the query that the object explains; full match -> 1.0.
    return len(overlap) / len(query_tokens)
