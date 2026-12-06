# CARLA DQN Driving Agent

A deep Q-learning (DQN) agent that learns to drive in the [CARLA](https://carla.org) simulator
without colliding. The agent sees only the front camera image and chooses between steering left,
straight or right at full throttle.

Techniques: experience replay, a target network, epsilon-greedy exploration, and a CNN
(Xception or a lighter 3-block CNN) that maps an image to one Q-value per action.

## Project structure

```
.
├── configs/
│   └── default.yaml          # all hyperparameters and settings
├── docs/
│   └── architecture.md       # how the pieces fit together
├── scripts/
│   ├── train.py              # train an agent
│   ├── evaluate.py           # drive with a trained model
│   └── sensor_demo.py        # check the CARLA connection and camera
├── src/carla_dqn/
│   ├── config.py             # typed settings, YAML loading, overrides
│   ├── reward.py             # reward function (edit this to change behaviour)
│   ├── environment.py        # CARLA environment: reset / step / close
│   ├── models.py             # Q-network architectures
│   ├── replay_buffer.py      # thread-safe replay memory
│   ├── agent.py              # DQN agent
│   ├── training.py           # training loop and checkpoints
│   ├── evaluation.py         # run a trained model
│   ├── utils.py              # seeding, GPU setup, epsilon schedule, FPS meter
│   └── cli.py                # command-line entry points
├── tests/                    # unit tests that need no simulator
├── pyproject.toml
└── requirements.txt
```

## Setup

1. Install and start a CARLA 0.9.x simulator (the default config expects it on `localhost:2000`).
2. Create a Python 3.8 to 3.10 environment and install the project:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Pin the `carla` version in `requirements.txt` and `pyproject.toml` to match your simulator.
If there is no matching wheel, set `CARLA_ROOT` to your CARLA folder and the egg file inside it is used.

## Usage

Check the connection and camera:

```bash
python scripts/sensor_demo.py --seconds 10
```

Train (models go to `models/`, TensorBoard logs to `logs/`):

```bash
python scripts/train.py --config configs/default.yaml
tensorboard --logdir logs
```

Any setting can be overridden from the command line:

```bash
python scripts/train.py --set training.episodes=200 --set model.architecture=cnn_64x3
```

Drive with a trained model:

```bash
python scripts/evaluate.py --model models/<run>-best.keras
```

The same commands are installed as `carla-dqn-train`, `carla-dqn-evaluate` and `carla-dqn-demo`.

## Customising the reward

The reward lives in [`src/carla_dqn/reward.py`](src/carla_dqn/reward.py) as the pure function
`compute_reward(speed_kmh, collided, cfg)`. The default is -200 on collision, +1 above 50 km/h
and -1 below it. Its constants are in the `reward:` section of `configs/default.yaml`. If your
reward needs more inputs (lane position, distance travelled, steering smoothness), extend the
`info` dict returned by `CarlaEnv.step()` and pass the new values into `compute_reward`.

## Tests

```bash
pytest
```

The tests cover the reward function, replay buffer and config loading, and do not need CARLA or a GPU.

## Credits

The approach follows Sentdex's "Self-driving cars with Carla and Python" tutorial series. This
project restructures and extends that code: modular package, YAML configuration, thread-safe replay,
guaranteed actor cleanup, TensorFlow 2 support and tests.
