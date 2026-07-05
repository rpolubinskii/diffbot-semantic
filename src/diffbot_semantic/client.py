from __future__ import annotations

import sys

import grpc

from diffbot_semantic.config import ConfigError, SemanticConfig, config_arg_parser, load_config_file
from diffbot_semantic.proto import semantic_map_pb2 as pb


def find_main() -> None:
    parser = config_arg_parser("Query diffbot-semantic Find.")
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--min-confidence", type=float, default=0.0)
    args = parser.parse_args()
    config = _load(args.config)

    request = pb.FindRequest(query=args.query, top_k=args.top_k, min_confidence=args.min_confidence)
    with grpc.insecure_channel(_target(config)) as channel:
        method = channel.unary_unary(
            "/diffbot.semantic.v1.SemanticMap/Find",
            request_serializer=pb.FindRequest.SerializeToString,
            response_deserializer=pb.FindResponse.FromString,
        )
        response = method(request)

    if not response.matches:
        print("no match")
        return
    for match in response.matches:
        print(_format_match(match))


def status_main() -> None:
    parser = config_arg_parser("Read diffbot-semantic GetStatus.")
    args = parser.parse_args()
    config = _load(args.config)

    with grpc.insecure_channel(_target(config)) as channel:
        method = channel.unary_unary(
            "/diffbot.semantic.v1.SemanticMap/GetStatus",
            request_serializer=pb.GetStatusRequest.SerializeToString,
            response_deserializer=pb.GetStatusResponse.FromString,
        )
        status = method(pb.GetStatusRequest())

    print(
        f"ready={status.ready} backend={status.backend} map_frame={status.map_frame} "
        f"objects={status.objects_tracked} frames={status.frames_processed} "
        f"last_update_age_s={status.last_update_age_s:.1f} pose_feed_live={status.pose_feed_live}"
    )
    if status.detail:
        print(status.detail)


def suggest_main() -> None:
    parser = config_arg_parser("Query diffbot-semantic SuggestFrontier.")
    parser.add_argument("query", nargs="?", default="")
    parser.add_argument("--max-alternatives", type=int, default=0)
    args = parser.parse_args()
    config = _load(args.config)

    request = pb.SuggestFrontierRequest(query=args.query, max_alternatives=args.max_alternatives)
    with grpc.insecure_channel(_target(config)) as channel:
        method = channel.unary_unary(
            "/diffbot.semantic.v1.SemanticMap/SuggestFrontier",
            request_serializer=pb.SuggestFrontierRequest.SerializeToString,
            response_deserializer=pb.SuggestFrontierResponse.FromString,
        )
        try:
            response = method(request)
        except grpc.RpcError as exc:
            if exc.code() == grpc.StatusCode.UNIMPLEMENTED:
                print(f"exploration unsupported: {exc.details()}", file=sys.stderr)
                sys.exit(3)
            raise

    if response.exploration_complete:
        print(f"exploration complete: {response.detail}")
        return
    if not response.suggestions:
        print(f"no suggestions: {response.detail}")
        return
    for suggestion in response.suggestions:
        print(
            f"{suggestion.kind}\tscore={suggestion.score:.3f}\t"
            f"({suggestion.pose.x:.2f}, {suggestion.pose.y:.2f}, yaw={suggestion.pose.yaw:.2f})\t"
            f"{suggestion.rationale}\t{dict(suggestion.metadata)}"
        )


def _format_match(match: pb.Match) -> str:
    metadata = dict(match.metadata)
    return (
        f"{match.label}\tconf={match.confidence:.3f}\t"
        f"({match.position.x:.2f}, {match.position.y:.2f})\t{metadata}"
    )


def _target(config: SemanticConfig) -> str:
    host = "127.0.0.1" if config.host in {"0.0.0.0", "::"} else config.host
    return f"{host}:{config.port}"


def _load(path) -> SemanticConfig:
    try:
        return load_config_file(path)
    except ConfigError as exc:
        print(f"Invalid config: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    find_main()
