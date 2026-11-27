# auga

`auga` builds elevation maps from metric depth frames and records and replays rigid-body motion from motion capture, for example OptiTrack over NatNet. Tracked bodies are masked out of the map.

<img src="docs/figures/fusion.svg" width="100%" alt="Four static depth cameras map a test bed while a motion-tracked rover drives across it. Cells under the rover are masked; cells whose height changed turn orange.">

*Simulated: four fixed depth cameras and a motion-tracked rover.*

<img src="docs/figures/test-floor.svg" width="100%" alt="Full orbit around a Gaussian-splat reconstruction of a sand test floor with rocks, craters and rover tracks.">

*A real lunar-analogue test floor as a Gaussian splat, from 15 OptiTrack and 3 IP-camera infrared views.*

## Usage

```sh
cargo install --locked auga_cli

# Try it without hardware: record, inspect and replay a synthetic take
scripts/try-auga.sh

# Record motion capture, inspect the take and export a replay
auga run --config deployment.toml --output take.augases
auga inspect --session take.augases --html take.html
auga replay --session take.augases --output replay.augaexp

# Publish a recorded take to ROS 2 over Zenoh
ZENOH_CONFIG=zenoh.json auga publish-replay take.augases

# Fuse external depth frames into a live elevation map
auga dem-live --mode client --connect tcp/127.0.0.1:7447
```

More in the [user guide](docs/user-guide.md) and [depth and change formats](docs/input-formats.md).
