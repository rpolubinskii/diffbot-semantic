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
