from __future__ import annotations

import logging
import signal
import sys
import threading
import time
from concurrent import futures

import grpc
from google.protobuf import timestamp_pb2

from diffbot_semantic.backend.base import BackendStatus, FrontierSuggestion, MatchResult, SemanticBackend
from diffbot_semantic.backend.fake_backend import FakeBackend
from diffbot_semantic.config import ConfigError, SemanticConfig, load_config
from diffbot_semantic.proto import semantic_map_pb2 as pb

LOGGER = logging.getLogger("diffbot_semantic")

SERVICE_NAME = "diffbot.semantic.v1.SemanticMap"
DEFAULT_DESCRIBE_RADIUS_M = 1.5


def build_backend(config: SemanticConfig) -> SemanticBackend:
    if config.backend == "fake":
        return FakeBackend(map_frame=config.map_frame)
    if config.backend == "dualmap":
        try:
            from diffbot_semantic.backend.dualmap_backend import DualMapBackend
        except ImportError as exc:
            raise ConfigError(f"dualmap backend selected but its dependencies are unavailable: {exc}") from exc
        return DualMapBackend(config)
    if config.backend == "onemap":
        try:
            from diffbot_semantic.backend.onemap.backend import OneMapBackend
        except ImportError as exc:
            raise ConfigError(f"onemap backend selected but its dependencies are unavailable: {exc}") from exc
        return OneMapBackend(config)
    raise ConfigError(f"Unsupported backend: {config.backend}")


class SemanticMapService:
    """Translates the proto contract to/from the active SemanticBackend.

    Backends own their own thread-safety; this service is a thin adapter.
    """

    def __init__(self, backend: SemanticBackend, config: SemanticConfig) -> None:
        self._backend = backend
        self._config = config

    def find(self, request: pb.FindRequest, _context: grpc.ServicerContext) -> pb.FindResponse:
        top_k = min(request.top_k or self._config.default_top_k, self._config.max_results)
        min_confidence = request.min_confidence or self._config.min_confidence
        matches = self._backend.find(request.query, top_k, min_confidence, request.validated_only)
        return pb.FindResponse(matches=[_match_to_proto(match) for match in matches])

    def list_objects(self, request: pb.ListObjectsRequest, _context: grpc.ServicerContext) -> pb.ListObjectsResponse:
        limit = min(request.limit or self._config.max_results, self._config.max_results)
        objects, total = self._backend.list_objects(limit, request.validated_only)
        return pb.ListObjectsResponse(
            objects=[_match_to_proto(match) for match in objects],
            total_tracked=total,
        )

    def describe_near(self, request: pb.DescribeNearRequest, _context: grpc.ServicerContext) -> pb.DescribeNearResponse:
        radius = request.radius or DEFAULT_DESCRIBE_RADIUS_M
        limit = min(request.limit or self._config.max_results, self._config.max_results)
        objects = self._backend.describe_near(request.point.x, request.point.y, radius, limit)
        return pb.DescribeNearResponse(objects=[_match_to_proto(match) for match in objects])

    def get_status(self, _request: pb.GetStatusRequest, _context: grpc.ServicerContext) -> pb.GetStatusResponse:
        return _status_to_proto(self._backend.status())

    def suggest_frontier(
        self, request: pb.SuggestFrontierRequest, context: grpc.ServicerContext
    ) -> pb.SuggestFrontierResponse:
        max_alternatives = min(request.max_alternatives or self._config.default_top_k, self._config.max_results)
        try:
            suggestions, complete, detail = self._backend.suggest_frontier(request.query, max_alternatives)
        except NotImplementedError as exc:
            context.abort(grpc.StatusCode.UNIMPLEMENTED, str(exc))
        return pb.SuggestFrontierResponse(
            suggestions=[_suggestion_to_proto(suggestion) for suggestion in suggestions],
            exploration_complete=complete,
            detail=detail,
        )


def create_server(config: SemanticConfig) -> grpc.Server:
    backend = build_backend(config)
    try:
        backend.start()
    except ModuleNotFoundError as exc:
        # Deferred heavy imports resolve at start(); a missing module here almost
        # always means the venv extra / run script does not match backend.type.
        raise ConfigError(
            f"backend '{config.backend}' failed to start: {exc}. "
            f"Sync its extra (uv sync --extra {config.backend}) and launch via ./run_{config.backend}.sh "
            f"so its repo is on PYTHONPATH."
        ) from exc
    service = SemanticMapService(backend, config)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
    method_handlers = {
        "Find": grpc.unary_unary_rpc_method_handler(
            service.find,
            request_deserializer=pb.FindRequest.FromString,
            response_serializer=pb.FindResponse.SerializeToString,
        ),
        "ListObjects": grpc.unary_unary_rpc_method_handler(
            service.list_objects,
            request_deserializer=pb.ListObjectsRequest.FromString,
            response_serializer=pb.ListObjectsResponse.SerializeToString,
        ),
        "DescribeNear": grpc.unary_unary_rpc_method_handler(
            service.describe_near,
            request_deserializer=pb.DescribeNearRequest.FromString,
            response_serializer=pb.DescribeNearResponse.SerializeToString,
        ),
        "GetStatus": grpc.unary_unary_rpc_method_handler(
            service.get_status,
            request_deserializer=pb.GetStatusRequest.FromString,
            response_serializer=pb.GetStatusResponse.SerializeToString,
        ),
        "SuggestFrontier": grpc.unary_unary_rpc_method_handler(
            service.suggest_frontier,
            request_deserializer=pb.SuggestFrontierRequest.FromString,
            response_serializer=pb.SuggestFrontierResponse.SerializeToString,
        ),
    }
    server.add_generic_rpc_handlers(
        (grpc.method_handlers_generic_handler(SERVICE_NAME, method_handlers),)
    )
    listen_addr = f"{config.host}:{config.port}"
    bound_port = server.add_insecure_port(listen_addr)
    if bound_port == 0:
        backend.stop()
        raise RuntimeError(f"Failed to bind gRPC server on {listen_addr}.")
    setattr(server, "_diffbot_semantic_backend", backend)
    return server


def serve(config: SemanticConfig) -> None:
    server = create_server(config)
    stop_event = threading.Event()

    def request_stop(signum: int, _frame: object) -> None:
        LOGGER.info("Received signal %s, stopping", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    server.start()
    LOGGER.info("diffbot-semantic listening on %s:%s (backend=%s)", config.host, config.port, config.backend)
    try:
        while not stop_event.wait(timeout=0.5):
            time.sleep(0)
    finally:
        server.stop(grace=5).wait()
        backend = getattr(server, "_diffbot_semantic_backend", None)
        if backend is not None:
            backend.stop()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        config = load_config()
    except ConfigError as exc:
        LOGGER.error("Invalid config: %s", exc)
        sys.exit(2)
    try:
        serve(config)
    except (RuntimeError, ConfigError) as exc:
        LOGGER.error("Startup failed: %s", exc)
        sys.exit(1)


def _match_to_proto(match: MatchResult) -> pb.Match:
    proto = pb.Match(
        label=match.label,
        confidence=match.confidence,
        position=pb.Pose2D(x=match.x, y=match.y, yaw=match.yaw),
        backend=match.backend,
        metadata=match.metadata,
    )
    if match.last_seen is not None:
        timestamp = timestamp_pb2.Timestamp()
        timestamp.FromDatetime(match.last_seen)
        proto.last_seen.CopyFrom(timestamp)
    return proto


def _suggestion_to_proto(suggestion: FrontierSuggestion) -> pb.FrontierSuggestion:
    return pb.FrontierSuggestion(
        pose=pb.Pose2D(x=suggestion.x, y=suggestion.y, yaw=suggestion.yaw),
        score=suggestion.score,
        kind=suggestion.kind,
        rationale=suggestion.rationale,
        metadata=suggestion.metadata,
    )


def _status_to_proto(status: BackendStatus) -> pb.GetStatusResponse:
    return pb.GetStatusResponse(
        ready=status.ready,
        backend=status.backend,
        map_frame=status.map_frame,
        frames_processed=status.frames_processed,
        objects_tracked=status.objects_tracked,
        last_update_age_s=status.last_update_age_s,
        pose_feed_live=status.pose_feed_live,
        detail=status.detail,
    )


if __name__ == "__main__":
    main()
