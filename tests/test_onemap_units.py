"""GPU/ROS-free unit tests for the OneMap backend adapter pieces.

Heavy-dependency tests skip when the onemap extra is not synced (base env).
"""

from __future__ import annotations

import math
import textwrap
from pathlib import Path

import pytest

from diffbot_semantic.config import ConfigError, load_config_file

np = pytest.importorskip("numpy")


def _write_config(tmp_path: Path, onemap_table: str = "") -> Path:
    config = tmp_path / "config.toml"
    config.write_text(
        textwrap.dedent(
            f"""
            [backend]
            type = "onemap"

            [onemap]
            onemap_root = "third_party/OneMap"
            clip_checkpoint_path = "models/onemap/clip.pth"
            {onemap_table}
            """
        )
    )
    return config


class TestConfig:
    def test_defaults(self, tmp_path):
        config = load_config_file(_write_config(tmp_path))
        assert config.backend == "onemap"
        om = config.onemap
        assert om.n_points == 300
        assert om.size_m == 30.0
        assert om.topic_prefix == "/semantic"
        assert om.preload_map_path is None
        assert om.similarity_low < om.similarity_high
        assert om.onemap_root.is_absolute()

    def test_requires_root_and_checkpoint(self, tmp_path):
        config = tmp_path / "config.toml"
        config.write_text('[backend]\ntype = "onemap"\n[onemap]\nonemap_root = "x"\n')
        with pytest.raises(ConfigError, match="clip_checkpoint_path"):
            load_config_file(config)

    def test_rejects_inverted_similarity_band(self, tmp_path):
        with pytest.raises(ConfigError, match="similarity_low/high"):
            load_config_file(_write_config(tmp_path, "similarity_low = 0.5\nsimilarity_high = 0.2"))


class TestPoseComposition:
    def test_level_camera_looking_along_map_x(self):
        from diffbot_semantic.backend.onemap.ingest import pose_matrix_from_odom

        # A level optical frame looking along map +x: optical z (view axis) -> map x,
        # optical x (image right) -> map -y, optical y (image down) -> map -z.
        # As a quaternion (xyzw): rotation matrix columns are those axes.
        # R_map_opt = [[0,0,1],[-1,0,0],[0,-1,0]]
        # quaternion for that matrix: (0.5, -0.5, 0.5, -0.5) up to sign
        t = pose_matrix_from_odom((1.0, 2.0, 0.13), (0.5, -0.5, 0.5, -0.5))
        # After the optical->x-forward correction the camera frame must be x-forward,
        # y-left, z-up in the map: identity rotation here.
        assert np.allclose(t[:3, :3], np.eye(3), atol=1e-9)
        assert np.allclose(t[:3, 3], [1.0, 2.0, 0.13])
        # Yaw extracted the way OneMap does it:
        assert math.isclose(math.atan2(t[1, 0], t[0, 0]), 0.0, abs_tol=1e-9)

    def test_yaw_90_degrees(self):
        from scipy.spatial.transform import Rotation

        from diffbot_semantic.backend.onemap.ingest import OPTICAL_FROM_XFWD, pose_matrix_from_odom

        # Build map->optical for a camera looking along map +y (robot yawed +90 deg):
        # R_map_xfwd = Rz(90); R_map_opt = R_map_xfwd @ OPTICAL_FROM_XFWD^-1... invert:
        r_map_xfwd = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        r_map_opt = r_map_xfwd @ np.linalg.inv(OPTICAL_FROM_XFWD)
        quat = Rotation.from_matrix(r_map_opt).as_quat()  # xyzw
        t = pose_matrix_from_odom((0.0, 0.0, 0.0), tuple(quat))
        yaw = math.atan2(t[1, 0], t[0, 0])
        assert math.isclose(yaw, math.pi / 2, abs_tol=1e-9)
        assert np.allclose(t[:3, :3], r_map_xfwd, atol=1e-9)


class TestDecode:
    def test_compressed_depth_roundtrip(self):
        cv2 = pytest.importorskip("cv2")
        from diffbot_semantic.backend.onemap.ingest import decode_compressed_depth

        depth_mm = np.full((8, 12), 1500, dtype=np.uint16)
        depth_mm[0, 0] = 0
        ok, png = cv2.imencode(".png", depth_mm)
        assert ok
        payload = b"\x00" * 12 + png.tobytes()  # 12-byte compressedDepth header
        depth_m = decode_compressed_depth(payload)
        assert depth_m.dtype == np.float32
        assert depth_m.shape == (8, 12)
        assert math.isclose(float(depth_m[4, 4]), 1.5, rel_tol=1e-6)
        assert float(depth_m[0, 0]) == 0.0

    def test_rgb_roundtrip(self):
        cv2 = pytest.importorskip("cv2")
        from diffbot_semantic.backend.onemap.ingest import decode_rgb

        bgr = np.zeros((4, 4, 3), dtype=np.uint8)
        bgr[:, :, 0] = 255  # blue in BGR
        ok, png = cv2.imencode(".png", bgr)
        assert ok
        rgb = decode_rgb(png.tobytes())
        assert rgb.shape == (4, 4, 3)
        assert rgb[0, 0, 2] == 255  # blue lands in the R-G-B last channel


class TestBackendContract:
    @pytest.fixture()
    def backend(self, tmp_path):
        pytest.importorskip("cv2")
        from diffbot_semantic.backend.onemap.backend import OneMapBackend

        config = load_config_file(_write_config(tmp_path))
        return OneMapBackend(config)

    def test_honest_empties_without_start(self, backend):
        assert backend.list_objects(limit=10) == ([], 0)
        assert backend.describe_near(0.0, 0.0, 2.0, 10) == []
        assert backend.find("couch", top_k=5, min_confidence=0.0) == []

    def test_status_not_ready_before_start(self, backend):
        status = backend.status()
        assert status.ready is False
        assert status.backend == "onemap"
        assert "find()" in status.detail

    def test_normalize_band(self, backend):
        assert backend._normalize(backend._om.similarity_low) == 0.0
        assert backend._normalize(backend._om.similarity_high) == 1.0
        mid = (backend._om.similarity_low + backend._om.similarity_high) / 2
        assert 0.4 < backend._normalize(mid) < 0.6

    def test_suggest_frontier_before_start(self, backend):
        suggestions, complete, detail = backend.suggest_frontier("couch", 3)
        assert suggestions == []
        assert complete is False
        assert "not started" in detail


def test_default_backend_raises_unimplemented():
    from diffbot_semantic.backend.fake_backend import FakeBackend

    backend = FakeBackend()
    if type(backend).suggest_frontier is not None:
        # FakeBackend overrides suggest_frontier (Phase 3); base classes without it must raise.
        from diffbot_semantic.backend.base import SemanticBackend

        class Bare(SemanticBackend):
            name = "bare"

            def find(self, *a, **k):
                return []

            def list_objects(self, *a, **k):
                return [], 0

            def describe_near(self, *a, **k):
                return []

            def status(self):
                raise NotImplementedError

        with pytest.raises(NotImplementedError, match="bare"):
            Bare().suggest_frontier("x", 1)
