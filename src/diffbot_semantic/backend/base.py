from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class MatchResult:
    """One located object in the map frame, backend-neutral."""

    label: str
    confidence: float          # normalized 0..1
    x: float
    y: float
    yaw: float = 0.0
    last_seen: datetime | None = None
    backend: str = ""
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass
class FrontierSuggestion:
    """One 'go here next' candidate: a map-frame robot goal, not an object."""

    x: float
    y: float
    yaw: float                 # approach bearing from the robot's last known pose
    score: float               # normalized 0..1 within one response
    kind: str                  # "frontier" (edge of explored space) | "poi" (unchecked high-similarity region)
    rationale: str
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass
class BackendStatus:
    ready: bool
    backend: str
    map_frame: str
    frames_processed: int = 0
    objects_tracked: int = 0
    last_update_age_s: float = -1.0   # <0 when never updated
    pose_feed_live: bool = False
    detail: str = ""


class SemanticBackend(ABC):
    """Query surface every backend (fake, DualMap, future OneMap) implements.

    The gRPC service depends only on this interface, so swapping the engine
    never touches the contract, the gateway, or the agent.
    """

    name: str = "base"

    def start(self) -> None:
        """Begin consuming sensor data / load persisted maps. Default no-op."""

    def stop(self) -> None:
        """Release resources and persist state. Default no-op."""

    @abstractmethod
    def find(self, query: str, top_k: int, min_confidence: float, validated_only: bool = False) -> list[MatchResult]:
        """Return up to top_k matches with confidence >= min_confidence.

        By default the backend's local/un-promoted map is searched too; such matches
        are tagged metadata['state']='provisional' and are low-trust (positions and
        labels may churn, and many are never promoted). Set validated_only to return
        only validated (promoted) objects.
        """

    @abstractmethod
    def list_objects(self, limit: int, validated_only: bool = False) -> tuple[list[MatchResult], int]:
        """Return (capped inventory, total tracked); by default includes un-promoted objects (validated_only drops them)."""

    @abstractmethod
    def describe_near(self, x: float, y: float, radius: float, limit: int) -> list[MatchResult]:
        """Return objects within radius of (x, y), nearest first, distance_m in metadata."""

    @abstractmethod
    def status(self) -> BackendStatus:
        """Report map health / coverage."""

    def suggest_frontier(self, query: str, max_alternatives: int) -> tuple[list[FrontierSuggestion], bool, str]:
        """Return (ranked suggestions, exploration_complete, detail) for directed exploration.

        Optional capability: backends without an exploration model (e.g. dualmap)
        keep this default, which the service maps to gRPC UNIMPLEMENTED. An empty
        query means pure coverage exploration.
        """
        raise NotImplementedError(f"backend '{self.name}' does not support exploration")
