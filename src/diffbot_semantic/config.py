from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 (DualMap target) lacks stdlib tomllib
    import tomli as tomllib


@dataclass(frozen=True)
class SemanticConfig:
    host: str
    port: int
    backend: str            # "fake" | "dualmap" | "onemap"
    default_top_k: int
    min_confidence: float
    max_results: int
    map_frame: str
    dualmap: "DualMapConfig | None"
    onemap: "OneMapConfig | None"


@dataclass(frozen=True)
class DualMapConfig:
    # diffbot-semantic points at DualMap's own Hydra config (composed at the repo
    # root) rather than duplicating its ROS/intrinsics schema.
    dualmap_root: Path          # DualMap repo root (on PYTHONPATH; CWD for relative paths)
    config_name: str            # Hydra config name to compose (e.g. "runner_ros")
    ros_stream_config_path: Path  # DualMap ros-stream yaml (absolute; may live outside the submodule)
    use_fastsam: bool           # FastSAM open-set supplement (in-view objects off the YOLO class list)
    publish_viz: bool           # publish DualMap's RViz topics (/annotated_image, /*_map/semantic, ...)
    use_rerun: bool             # DualMap's native Rerun viewer (richer labeled 3D; needs a display)
    preload_map_path: Path | None
    save_map_path: Path | None
    # Confidence calibration: raw MobileCLIP cosine in [low, high] -> [0, 1].
    similarity_low: float
    similarity_high: float


@dataclass(frozen=True)
class OneMapConfig:
    onemap_root: Path             # OneMap repo root (put on PYTHONPATH by run_onemap.sh)
    clip_checkpoint_path: Path    # SED-extracted CLIP weights (scripts/download_onemap_weights.sh)
    # Grid geometry: size_m metres per side, n_points cells per side, robot start at center.
    n_points: int
    size_m: float
    agent_radius: float
    # OneMap MappingConf passthrough (see third_party/OneMap/config/mapping_conf.py;
    # obstacle_min/max are heights relative to the first camera pose, camera z ~0.13 m).
    blur_kernel_size: float
    obstacle_map_threshold: float
    fully_explored_threshold: float
    checked_map_threshold: float
    depth_factor: float
    gradient_factor: float
    optimal_object_distance: float
    optimal_object_factor: float
    obstacle_min: float
    obstacle_max: float
    filter_stairs: bool
    floor_level: float
    floor_threshold: float
    # Depth readings beyond this are discarded at ingest. RealSense depth through
    # window glass reports phantom 10 m+ surfaces that project features into
    # never-revisited cells outside the apartment; indoor D4xx depth past ~5 m is
    # unreliable regardless.
    max_depth_m: float
    # Frontier scoring lookahead (metres past the frontier midpoint).
    frontier_depth_m: float
    # Confidence calibration: raw SED cosine in [low, high] -> [0, 1]. Map cells hold
    # confidence-weighted averages of dense features, so cosines run far lower than
    # image-level CLIP (or DualMap's MobileCLIP crops).
    similarity_low: float
    similarity_high: float
    preload_map_path: Path | None
    save_map_path: Path | None
    autosave_interval_s: float    # 0 = save only on stop()
    topic_prefix: str             # robot export feed prefix, e.g. "/semantic"
    use_rerun: bool               # spawn a rerun viewer (calibration/debug only)


SUPPORTED_BACKENDS = {"fake", "dualmap", "onemap"}

DEFAULT_CONFIG_PATH = Path("config.toml")


class ConfigError(ValueError):
    pass


def config_arg_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to diffbot-semantic TOML config.")
    return parser


def load_config(argv: list[str] | None = None) -> SemanticConfig:
    parser = config_arg_parser("Run the DiffBot semantic-map gRPC service.")
    args = parser.parse_args(argv)
    return load_config_file(args.config)


def load_config_file(path: Path) -> SemanticConfig:
    data = _read_toml(path)
    grpc_config = _table(data, "grpc")
    backend_config = _table(data, "backend")

    backend = _string(backend_config, "type", "fake")
    if backend not in SUPPORTED_BACKENDS:
        supported = ", ".join(sorted(SUPPORTED_BACKENDS))
        raise ConfigError(f"{path}: backend.type must be one of: {supported}.")

    default_top_k = _integer(backend_config, "default_top_k", 5)
    if default_top_k < 1:
        raise ConfigError(f"{path}: backend.default_top_k must be at least 1.")
    min_confidence = _float(backend_config, "min_confidence", 0.0)
    if not 0 <= min_confidence <= 1:
        raise ConfigError(f"{path}: backend.min_confidence must be between 0 and 1.")
    max_results = _integer(backend_config, "max_results", 20)
    if max_results < 1:
        raise ConfigError(f"{path}: backend.max_results must be at least 1.")
    map_frame = _string(backend_config, "map_frame", "map")

    dualmap = _dualmap_config(path, _table(data, "dualmap")) if backend == "dualmap" else None
    onemap = _onemap_config(path, _table(data, "onemap")) if backend == "onemap" else None

    return SemanticConfig(
        host=_string(grpc_config, "host", "0.0.0.0"),
        port=_integer(grpc_config, "port", 50053),
        backend=backend,
        default_top_k=default_top_k,
        min_confidence=min_confidence,
        max_results=max_results,
        map_frame=map_frame,
        dualmap=dualmap,
        onemap=onemap,
    )


def _dualmap_config(path: Path, data: dict[str, Any]) -> DualMapConfig:
    dualmap_root = _optional_string(data, "dualmap_root")
    if not dualmap_root:
        raise ConfigError(f"{path}: dualmap.dualmap_root is required when backend.type = \"dualmap\".")
    ros_stream = _optional_string(data, "ros_stream_config_path")
    if not ros_stream:
        raise ConfigError(f"{path}: dualmap.ros_stream_config_path is required when backend.type = \"dualmap\".")
    # MobileCLIP-S2/datacompdr text-image cosines run high (~0.37 absent .. ~0.61
    # present, measured on DiffBot data); calibrate precisely on the Phase-2 bench.
    similarity_low = _float(data, "similarity_low", 0.48)
    similarity_high = _float(data, "similarity_high", 0.62)
    if not 0 <= similarity_low < similarity_high <= 1:
        raise ConfigError(f"{path}: dualmap.similarity_low/high must satisfy 0 <= low < high <= 1.")
    # Resolve to absolute: DualMapBackend chdir()s into dualmap_root, so any
    # relative path would otherwise break (or resolve inside the submodule).
    preload_map = _optional_path(path, data, "preload_map_path")
    save_map = _optional_path(path, data, "save_map_path")
    return DualMapConfig(
        dualmap_root=_path(path, dualmap_root).resolve(),
        config_name=_string(data, "config_name", "runner_ros"),
        ros_stream_config_path=_path(path, ros_stream).resolve(),
        use_fastsam=_boolean(data, "use_fastsam", False),
        publish_viz=_boolean(data, "publish_viz", False),
        use_rerun=_boolean(data, "use_rerun", False),
        preload_map_path=preload_map.resolve() if preload_map else None,
        save_map_path=save_map.resolve() if save_map else None,
        similarity_low=similarity_low,
        similarity_high=similarity_high,
    )


def _onemap_config(path: Path, data: dict[str, Any]) -> OneMapConfig:
    onemap_root = _optional_string(data, "onemap_root")
    if not onemap_root:
        raise ConfigError(f"{path}: onemap.onemap_root is required when backend.type = \"onemap\".")
    clip_checkpoint = _optional_string(data, "clip_checkpoint_path")
    if not clip_checkpoint:
        raise ConfigError(f"{path}: onemap.clip_checkpoint_path is required when backend.type = \"onemap\".")
    n_points = _integer(data, "n_points", 300)
    size_m = _float(data, "size_m", 30.0)
    if n_points < 10 or size_m <= 0:
        raise ConfigError(f"{path}: onemap.n_points/size_m must be positive (grid geometry).")
    # Calibrated 2026-07-04 on semantic_eval_20260628_120412: absent-query peaks
    # 0.045..0.102 (P95~0.10), present-object peaks 0.111..0.187 (median~0.16).
    similarity_low = _float(data, "similarity_low", 0.10)
    similarity_high = _float(data, "similarity_high", 0.17)
    if not -1 <= similarity_low < similarity_high <= 1:
        raise ConfigError(f"{path}: onemap.similarity_low/high must satisfy -1 <= low < high <= 1.")
    preload_map = _optional_path(path, data, "preload_map_path")
    save_map = _optional_path(path, data, "save_map_path")
    return OneMapConfig(
        onemap_root=_path(path, onemap_root).resolve(),
        clip_checkpoint_path=_path(path, clip_checkpoint).resolve(),
        n_points=n_points,
        size_m=size_m,
        agent_radius=_float(data, "agent_radius", 0.18),
        blur_kernel_size=_float(data, "blur_kernel_size", 0.05),
        obstacle_map_threshold=_float(data, "obstacle_map_threshold", 0.5),
        fully_explored_threshold=_float(data, "fully_explored_threshold", 0.3),
        checked_map_threshold=_float(data, "checked_map_threshold", 0.3),
        depth_factor=_float(data, "depth_factor", 0.01),
        gradient_factor=_float(data, "gradient_factor", 0.1),
        optimal_object_distance=_float(data, "optimal_object_distance", 2.0),
        optimal_object_factor=_float(data, "optimal_object_factor", 2.5),
        obstacle_min=_float(data, "obstacle_min", -0.05),
        obstacle_max=_float(data, "obstacle_max", 1.5),
        filter_stairs=_boolean(data, "filter_stairs", False),
        floor_level=_float(data, "floor_level", -0.13),
        floor_threshold=_float(data, "floor_threshold", -0.3),
        max_depth_m=_float(data, "max_depth_m", 5.0),
        frontier_depth_m=_float(data, "frontier_depth_m", 2.5),
        similarity_low=similarity_low,
        similarity_high=similarity_high,
        preload_map_path=preload_map.resolve() if preload_map else None,
        save_map_path=save_map.resolve() if save_map else None,
        autosave_interval_s=_float(data, "autosave_interval_s", 0.0),
        topic_prefix=_string(data, "topic_prefix", "/semantic"),
        use_rerun=_boolean(data, "use_rerun", False),
    )


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as file:
            parsed = tomllib.load(file)
    except FileNotFoundError as exc:
        raise ConfigError(f"Config file not found: {path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ConfigError(f"{path}: config root must be a TOML table.")
    return parsed


def _table(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.get(key, {})
    if not isinstance(value, dict):
        raise ConfigError(f"{key} must be a TOML table.")
    return value


def _string(data: dict[str, Any], key: str, default: str) -> str:
    value = data.get(key, default)
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{key} must be a non-empty string.")
    return value


def _optional_string(data: dict[str, Any], key: str) -> str | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{key} must be a non-empty string when set.")
    return value


def _integer(data: dict[str, Any], key: str, default: int) -> int:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{key} must be an integer.")
    return value


def _float(data: dict[str, Any], key: str, default: float) -> float:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"{key} must be a number.")
    return float(value)


def _boolean(data: dict[str, Any], key: str, default: bool) -> bool:
    value = data.get(key, default)
    if not isinstance(value, bool):
        raise ConfigError(f"{key} must be a boolean.")
    return value


def _path(config_path: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return config_path.parent / path


def _optional_path(config_path: Path, data: dict[str, Any], key: str) -> Path | None:
    value = _optional_string(data, key)
    if value is None:
        return None
    return _path(config_path, value)
