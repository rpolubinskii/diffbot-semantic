# diffbot-semantic

Semantic-map gRPC service for DiffBot. Answers **"where is X"** in the robot's
`map` frame; the MCP layer derives a navigable standoff goal from those object
locations before calling `nav.move_to`. It is the offboard semantic
layer (runs on the 3090, not the robot); the agent reaches it only through
`diffbot-mcp`'s `semantic.*` tools, mirroring `speak.say` → `diffbot-audio`.

The query contract is **backend-agnostic** (`SemanticBackend` ABC): a `FakeBackend`
for tests/bring-up today, [DualMap](https://github.com/Eku127/DualMap) as the first
real backend, and OneMap as a planned drop-in behind the same `Find` query. Design
record: `diffbot-dev/dualmap-integration.md` (§2 contract) and
`diffbot-dev/research-semantic-navigation.md`.

## gRPC contract (`:50053`)

`SemanticMap` — `proto/semantic_map.proto`:

- `Find(query, top_k, min_confidence)` → ranked `Match`es (label, normalized
  confidence, map-frame `Pose2D`, `last_seen`, metadata).
- `ListObjects(limit)` → capped inventory snapshot.
- `DescribeNear(point, radius, limit)` → objects around a point (`distance_m` in metadata).
- `GetStatus()` → readiness, frames processed, objects tracked, last-update age, pose-feed liveness.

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
  live map. Runtime verified on the 3090; live mapping pending the data feed/bag.
