from diffbot_semantic.backend.fake_backend import FakeBackend


def test_find_exact_and_alias():
    backend = FakeBackend()
    [match] = backend.find("couch", top_k=5, min_confidence=0.5)
    assert match.label == "couch"
    assert match.confidence == 1.0
    assert (match.x, match.y) == (2.4, -1.1)

    [alias] = backend.find("sofa", top_k=5, min_confidence=0.5)
    assert alias.label == "couch"


def test_find_ranks_by_token_overlap():
    matches = FakeBackend().find("kitchen table", top_k=5, min_confidence=0.0)
    assert matches[0].label == "dining_table"
    assert matches[0].confidence == 1.0
    confidences = [match.confidence for match in matches]
    assert confidences == sorted(confidences, reverse=True)


def test_find_respects_min_confidence_and_top_k():
    backend = FakeBackend()
    assert backend.find("unicorn", top_k=5, min_confidence=0.0) == []
    assert len(backend.find("table", top_k=2, min_confidence=0.0)) == 2
    assert backend.find("kitchen table", top_k=5, min_confidence=0.99)[0].label == "dining_table"
    assert all(m.confidence >= 0.99 for m in backend.find("kitchen table", top_k=5, min_confidence=0.99))


def test_describe_near_filters_radius_and_orders_by_distance():
    near = FakeBackend().describe_near(2.4, -1.1, radius=1.5, limit=10)
    assert "couch" in {match.label for match in near}
    distances = [float(match.metadata["distance_m"]) for match in near]
    assert distances == sorted(distances)


def test_provisional_returned_by_default_and_dropped_when_validated_only():
    backend = FakeBackend()
    [match] = backend.find("plant", top_k=5, min_confidence=0.0)
    assert match.label == "potted_plant"
    assert match.metadata["state"] == "provisional"
    assert match.metadata["is_low_mobility"] == "False"

    assert backend.find("plant", top_k=5, min_confidence=0.0, validated_only=True) == []


def test_list_objects_validated_only_flag():
    everything, total_all = FakeBackend().list_objects(limit=50)
    assert total_all == 9
    assert any(match.metadata["state"] == "provisional" for match in everything)

    promoted, total = FakeBackend().list_objects(limit=50, validated_only=True)
    assert total == 7
    assert all(match.metadata["state"] == "promoted" for match in promoted)


def test_status_reports_inventory():
    status = FakeBackend().status()
    assert status.ready and status.backend == "fake"
    assert status.objects_tracked == 9


def test_suggest_frontier_ranked_and_capped():
    suggestions, complete, detail = FakeBackend().suggest_frontier("mug", max_alternatives=5)
    assert not complete and detail == ""
    assert [s.kind for s in suggestions] == ["frontier", "poi"]
    scores = [s.score for s in suggestions]
    assert scores == sorted(scores, reverse=True)
    assert "mug" in suggestions[0].rationale

    capped, _, _ = FakeBackend().suggest_frontier("", max_alternatives=1)
    assert len(capped) == 1


def test_suggest_frontier_grpc_unimplemented_for_backends_without_it():
    import grpc
    import pytest

    from diffbot_semantic.backend.base import SemanticBackend
    from diffbot_semantic.config import SemanticConfig
    from diffbot_semantic.proto import semantic_map_pb2 as pb
    from diffbot_semantic.service import SemanticMapService

    class NoExploreBackend(FakeBackend):
        name = "noexplore"
        suggest_frontier = SemanticBackend.suggest_frontier  # keep the base default

    config = SemanticConfig(
        host="127.0.0.1", port=0, backend="fake", default_top_k=5,
        min_confidence=0.0, max_results=20, map_frame="map", dualmap=None, onemap=None,
    )
    service = SemanticMapService(NoExploreBackend(), config)

    class AbortRecorder:
        def abort(self, code, details):
            raise _Aborted(code, details)

    class _Aborted(Exception):
        def __init__(self, code, details):
            self.code, self.details = code, details

    with pytest.raises(Exception) as exc_info:
        service.suggest_frontier(pb.SuggestFrontierRequest(query="x"), AbortRecorder())
    assert exc_info.value.code == grpc.StatusCode.UNIMPLEMENTED
    assert "noexplore" in exc_info.value.details
