# diffbot-semantic

Semantic-map gRPC service for DiffBot. Answers **"where is X"** in the robot's
`map` frame; the MCP layer derives a navigable standoff goal from those object
locations before calling `nav.move_to`. It is the offboard semantic
layer (runs on the 3090, not the robot); the agent reaches it only through
`diffbot-mcp`'s `semantic.*` tools, mirroring `speak.say` → `diffbot-audio`.

The query contract is **backend-agnostic** (`SemanticBackend` ABC): a `FakeBackend`
for tests/bring-up, [DualMap](https://github.com/Eku127/DualMap) (object database),
and [OneMap](https://github.com/KTH-RPL/OneMap) (dense CLIP grid + directed
exploration) behind the same `Find` query. Design record:
`diffbot-dev/dualmap-integration.md` (§2 contract) and
`diffbot-dev/research-semantic-navigation.md`.

## gRPC contract (`:50053`)

`SemanticMap` — `proto/semantic_map.proto`:

- `Find(query, top_k, min_confidence)` → ranked `Match`es (label, normalized
  confidence, map-frame `Pose2D`, `last_seen`, metadata).
- `ListObjects(limit)` → capped inventory snapshot.
- `DescribeNear(point, radius, limit)` → objects around a point (`distance_m` in metadata).
- `GetStatus()` → readiness, frames processed, objects tracked, last-update age, pose-feed liveness.
- `SuggestFrontier(query, max_alternatives)` → ranked map-frame robot goals for
  directed exploration (frontiers + low-confidence points of interest), with
  rationale and `exploration_complete`. Optional capability: backends without an
  exploration model (fake implements a canned one; dualmap does not) answer
  `UNIMPLEMENTED`, which diffbot-mcp surfaces as `exploration_unsupported`.

`min_confidence`, result caps, and confidence normalization are enforced
server-side; every `Match` carries `last_seen` so staleness is the caller's signal.
"No match" is a normal answer.

## Configuration

`config.toml` (`--config` to override). `[backend].type` selects `fake` (default) or
`dualmap`; the `[dualmap]` table points at DualMap's own Hydra YAML rather than
duplicating its ROS/intrinsics schema.

## Running (fake backend — no GPU)

```bash
uv sync                                  # Python 3.12 venv, base deps only
uv run diffbot-semantic                  # serves :50053 (fake backend)
```

Smoke test:

```bash
uv run diffbot-semantic &
uv run diffbot-semantic-find "couch"
uv run diffbot-semantic-status
```

Regenerate the protobuf stubs after editing the `.proto`:

```bash
uv run --with grpcio-tools python -m grpc_tools.protoc \
  -I src/diffbot_semantic/proto \
  --python_out=src/diffbot_semantic/proto \
  src/diffbot_semantic/proto/semantic_map.proto
```

## DualMap backend runtime (3090, Python 3.12 + ROS 2 + CUDA)

The `dualmap` backend embeds DualMap in-process. It runs **natively under system
Python 3.12** (Jazzy's `rclpy`/`cv_bridge` are 3.12-only on this host); torch+CUDA,
the DualMap stack, and `rclpy` coexist in one interpreter — no conda/Docker.

```bash
git submodule update --init third_party/DualMap   # DualMap pinned at 157235e
uv sync --extra dualmap                            # adds the heavy GPU stack
                                                   # (torch/CUDA, open3d, ultralytics,
                                                   # open_clip, mobileclip, clip fork)
```

Set `[backend].type = "dualmap"` + the `[dualmap]` table in `config.toml`, then launch
via the wrapper — it sources ROS 2 (for `rclpy`/`cv_bridge`), puts the DualMap repo on
`PYTHONPATH`, and runs the 3.12 venv entrypoint (plain `uv run` does none of these, so
`import applications`/`rclpy` fail):

```bash
./run_dualmap.sh                 # override distro: ROS_SETUP=/opt/ros/<distro>/setup.bash ./run_dualmap.sh
```

Live mapping additionally needs the robot→PC RGB-D + map-frame Odometry feed (or a
recorded bag) — see
`diffbot-dev/dualmap-integration.md`.

### Replaying pre-rename bags

The robot export topics were renamed `/dualmap/*` → `/semantic/*` (2026-07).
Bags recorded before the rename replay with:

```bash
ros2 bag play <bag> \
  --remap /dualmap/color/image_raw/compressed:=/semantic/color/image_raw/compressed \
          /dualmap/aligned_depth/image_raw/compressedDepth:=/semantic/aligned_depth/image_raw/compressedDepth \
          /dualmap/color/camera_info:=/semantic/color/camera_info \
          /dualmap/odom:=/semantic/odom
```

## OneMap backend runtime (3090, Python 3.12 + ROS 2 + CUDA)

The `onemap` backend embeds OneMap's dense CLIP-feature grid in-process (never its
`Navigator` — Nav2 plans, the agent decides). Each `Find` computes a similarity
heatmap over the grid; `SuggestFrontier` scores frontiers and low-confidence
points of interest against the query. `ListObjects`/`DescribeNear` are honestly
empty: a feature field has no object inventory.

**The `onemap` and `dualmap` extras are mutually exclusive** — SED's open_clip
fork installs under the same `open_clip_torch` dist name as the vanilla package
DualMap needs. Switching backends means re-syncing (fast with a warm uv cache).

```bash
sudo apt install cmake libeigen3-dev                 # planning_utils_cpp build deps
git submodule update --init third_party/OneMap       # pinned at 0b565fd
uv sync --extra onemap                                # torch/CUDA, SED open_clip fork,
                                                      # detectron2 (built against torch),
                                                      # planning_utils_cpp (pybind11)
./scripts/download_onemap_weights.sh                  # models/onemap/clip.pth (~1.4 GB)
# first model load fetches the laion2b convnext base via the HF cache (one-time)
```

Set `[backend].type = "onemap"` + the `[onemap]` table in `config.toml`, then:

```bash
./run_onemap.sh                  # override distro: ROS_SETUP=/opt/ros/<distro>/setup.bash ./run_onemap.sh
```

Smoke-test against a recorded bag (see "Replaying pre-rename bags" below), then:

```bash
uv run diffbot-semantic-find "couch"
uv run diffbot-semantic-suggest "kitchen sink"   # ranked exploration goals
```

## Tests

```bash
# PYTEST_DISABLE_PLUGIN_AUTOLOAD avoids a sourced ROS env leaking its pytest
# plugins (launch_testing, ament_*) into this venv via PYTHONPATH.
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --no-sync --group dev pytest -q
```

## Backends

- **fake** — deterministic in-memory apartment; exercises the whole contract and
  the `diffbot-mcp` tools with no GPU, ROS, or DualMap process.
- **dualmap** — embeds `dualmap.core.Dualmap` in-process, runs its ROS2 mapping node
  on a daemon thread (consuming relayed RGB-D + map-frame Odometry), and queries the
  live map. Object database: full ListObjects/DescribeNear; no exploration.
- **onemap** — embeds OneMap's dense CLIP grid; own rclpy ingest node over the same
  `/semantic/*` feed. Find via similarity-heatmap peaks; SuggestFrontier for directed
  exploration; map persisted via `preload_map_path`/`save_map_path` (torch snapshot).
  Validated on the 2026-06-28 eval bag (676 frames, find + suggest + persistence
  round-trip; similarity band calibrated: absent ≤0.10, present 0.11–0.19).
