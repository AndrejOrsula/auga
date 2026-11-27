# User guide

## Prerequisites and install

From the repository root of the checkout, install with rustup and Rust 1.98.1. The demo uses Bash, `seq`, and `cmp`.

```sh
cargo install --locked --path crates/auga_cli
```

`auga config schema` lists configuration fields, units, limits, and defaults.

## Try the synthetic demo

```sh
OUT_DIR=$(mktemp -d /tmp/auga-demo.XXXXXX)
scripts/try-auga.sh "$OUT_DIR" 10
```

Open `$OUT_DIR/demo.html` to see the recording. The demo checks that two replay exports match byte for byte.

## Record and inspect NatNet

In the same shell, copy the demo configuration.

```sh
cp "$OUT_DIR/demo.toml" deployment.toml
```

1. Set `source.interface` to the local IPv4 address on the NatNet network. Match the server address, ports, delivery mode, and rate.
2. Set `source.body_name` and `body.name` to the Motive rigid-body name. Replace the example deployment, hull, and dimensions.

On Linux, multicast needs the data port free on every local IPv4 address in the network namespace.

Record to a new path. Open the HTML report for tracking identity, gaps, health, and the replay verdict.

```sh
auga run --config deployment.toml --output take.augases
auga inspect --session take.augases --html take.html
```

`run` can leave a partial file on failure. Use a new path to retry. Exit 0 from `inspect` means the file opened.

Export the replay.

```sh
auga replay --session take.augases --output replay.augaexp
```

Replay orders events by timestamp, source, and sequence. Byte-for-byte comparisons require the same version, config, session, and pinned CPU environment. Use the CPU reference tolerances across backends.

## Publish a recording to ROS 2

Use ROS 2 Jazzy with `rmw_zenoh_cpp` and `diagnostic_msgs`. Source ROS in each shell. Save this as `zenoh.json`.

```json
{
  "mode": "client",
  "connect": { "endpoints": ["tcp/127.0.0.1:7447"] },
  "scouting": { "multicast": { "enabled": false } }
}
```

Start the router in one terminal.

```sh
ros2 run rmw_zenoh_cpp rmw_zenohd
```

Subscribe to health in a second terminal.

```sh
ROS_DOMAIN_ID=0 RMW_IMPLEMENTATION=rmw_zenoh_cpp ros2 topic echo --no-daemon --once /auga/health diagnostic_msgs/msg/DiagnosticArray
```

Publish the take in a third terminal from the directory containing `zenoh.json`.

```sh
ZENOH_CONFIG=zenoh.json auga publish-replay take.augases
```

Replay schedules `/auga/dem`, `/auga/cloud`, and `/auga/health` at recorded speed on domain 0. Slow delivery can delay publication.

## Run the live depth demonstrator

Connect to a local router, or set `ZENOH_CONFIG` to its config file.

```sh
auga dem-live --mode client --connect tcp/127.0.0.1:7447
```

Use one producer timeline. Out-of-order timestamps can misstate freshness. The first cloud waits for a pause in input or normal exit. After the first cloud, `--period-ms` also triggers updates as input timestamps advance. [Depth and change formats](input-formats.md)

The map reports the highest supported surface per column, including overhangs.

| Cell | Meaning |
|---|---|
| `Observed` | Current measured height |
| `Stale` | Previous height, aged out or marked by a change hint |
| `Unobserved` | No supported height or uncertainty |

Cloud `variance` measures voxel and interpolation spread. It excludes input range, pose, and calibration uncertainty. Predicted depths also need independent validation, especially on dark, texture-poor terrain. [LuMon benchmark](https://arxiv.org/abs/2604.09352)

## Algorithm context

Sparse 8 × 8 × 8 voxel blocks hold weighted signed-distance measurements. The elevation map uses supported zero crossings. [Nießner et al., *Voxel Hashing*](https://www.graphics.stanford.edu/~niessner/niessner2013hashing.html)
