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
    backend: str            # "fake" | "dualmap"
    default_top_k: int
    min_confidence: float
    max_results: int
    map_frame: str
    dualmap: "DualMapConfig | None"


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


SUPPORTED_BACKENDS = {"fake", "dualmap"}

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

    return SemanticConfig(
        host=_string(grpc_config, "host", "0.0.0.0"),
        port=_integer(grpc_config, "port", 50053),
        backend=backend,
        default_top_k=default_top_k,
        min_confidence=min_confidence,
        max_results=max_results,
        map_frame=map_frame,
        dualmap=dualmap,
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
