# CARLA DQN Driving Agent

A deep Q-learning (DQN) agent that learns to drive in the [CARLA](https://carla.org) simulator
without colliding and while staying in its lane. The agent sees only the front camera and chooses
between steering left, straight or right at full throttle.

The approach follows Sentdex's "Self-driving cars with Carla and Python" tutorial series. This
project rebuilds it as a configurable, reproducible package and improves on the original in
the three areas listed below.

## What this project improves

The original tutorial code is a good introduction, but it has weaknesses that limit how well the
agent can learn and how far its results can be trusted. Here is what changed.

### 1. A richer reward and correct episode endings

| Original | Here | Problem solved |
|---|---|---|
| Reward = -200 on a crash, otherwise +1 above 50 km/h and -1 below | Adds rewards for distance driven, lane centring, a penalty for crossing lane markings, and a penalty for jerky steering | The agent can no longer score well by driving fast in a straight line across the road. It is pushed towards smooth, lane-keeping driving. |
| A 10-second time-out counted as a crash ending | `terminated` (crash) and `truncated` (time limit) are separate; only a crash cuts off future value | The agent no longer learns that "the future is worth nothing" just because the clock ran out. |

New sensors and measurements: a lane-invasion sensor and the car's distance from the lane centre,
via the map's waypoints. The reward is a pure function in [`reward.py`](src/carla_dqn/reward.py), so it
is easy to change and unit test.

### 2. A stronger learning algorithm and better observations

| Original | Here | Problem solved |
|---|---|---|
| Plain DQN | **Double DQN** (on by default) | Reduces the over-estimation of Q-values that makes plain DQN unstable. |
| Mean squared error | **Huber loss** plus gradient clipping | One -200 crash no longer produces a huge, destabilising gradient. |
| One camera frame | **4 stacked frames** | A single image has no motion; stacking lets the network infer speed and direction. |
| 640x480 colour image into Xception trained from scratch | **128x96 grayscale** into a light CNN (Xception still available) | Far less compute and data needed per step, so training is practical on ordinary hardware. |
| Single output head | Optional **dueling head** (value + advantage) | Learns which states are good independently of the action, which speeds up learning. |
| Target network updated by a mistyped counter | Target network synced every N episodes | Fixes a bug that made the update timing wrong. |

### 3. A reproducible, more realistic environment, and real evaluation

| Original | Here | Problem solved |
|---|---|---|
| Real-time simulation with training on a second thread | **Synchronous mode**: exactly one fixed step per action, training in the same loop | Results no longer depend on how fast your computer is; the ratio of acting to learning is identical every run. |
| One map, one kind of weather, empty roads | Random weather, optional map changes, optional traffic (NPC cars) | Reduces memorising one road in one lighting; the agent has to generalise. |
| Reward curves only | `evaluate` runs fixed-seed episodes and reports collision rate, collisions per km, lane invasions per km and distance, saved as JSON | You can measure whether a change actually helped, and compare models fairly. |
| Hard-coded settings and paths | Everything in one YAML file with command-line overrides, and the config is saved next to each run's logs | Experiments are repeatable and documented. |
| Actors leaked when a run crashed | Guaranteed cleanup, and the simulator's original mode is restored on exit | Crashes no longer leave CARLA stuck in synchronous mode or with leftover cars. |

**Honest status:** these are design improvements. The code has not yet been run against a CARLA
server, and I have not benchmarked it against the original. Use `scripts/evaluate.py` on both to
get real numbers for your own report.

**Not included yet:** prioritised experience replay, pedestrians, braking or continuous throttle
actions (the car always uses full throttle), and a continuous-action algorithm such as SAC.

## Project structure

```
.
├── configs/
│   └── default.yaml          # all hyperparameters and settings
├── docs/
│   └── architecture.md       # how the pieces fit together
├── scripts/
│   ├── train.py              # train an agent
│   ├── evaluate.py           # evaluate a trained model and report metrics
│   └── sensor_demo.py        # check the CARLA connection, camera and sensors
├── src/carla_dqn/
│   ├── config.py             # typed settings, YAML loading, overrides
│   ├── reward.py             # reward function (edit this to change behaviour)
│   ├── environment.py        # synchronous CARLA environment: reset / step / close
│   ├── observation.py        # resize, grayscale and frame stacking
│   ├── models.py             # Q-network architectures (CNN, Xception, dueling head)
│   ├── replay_buffer.py      # experience replay memory
│   ├── agent.py              # DQN / Double DQN agent
│   ├── training.py           # training loop and checkpoints
│   ├── evaluation.py         # fixed-seed evaluation
│   ├── metrics.py            # per-episode results and summary statistics
│   ├── utils.py              # seeding, GPU setup, epsilon schedule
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

Check the connection, camera and sensors:

```bash
python scripts/sensor_demo.py --seconds 10
```

Train (models go to `models/`, TensorBoard logs and a copy of the config to `logs/<run>/`):

```bash
python scripts/train.py --config configs/default.yaml
tensorboard --logdir logs
```

Any setting can be overridden from the command line:

```bash
python scripts/train.py --set training.episodes=200 --set env.n_npc_vehicles=20
python scripts/train.py --set agent.double_dqn=false --set model.loss=mse   # plain-DQN baseline
```

Evaluate a trained model on 20 fixed-seed episodes (the report is written to `results/`):

```bash
python scripts/evaluate.py --model models/<run>-best.keras --episodes 20
python scripts/evaluate.py --model models/<run>-best.keras --preview --realtime   # watch it drive
```

The same commands are installed as `carla-dqn-train`, `carla-dqn-evaluate` and `carla-dqn-demo`.

## Customising the reward

The reward lives in [`src/carla_dqn/reward.py`](src/carla_dqn/reward.py) as
`compute_reward(inputs, cfg)`. Its weights are in the `reward:` section of `configs/default.yaml`.
To add a new signal, compute it in `CarlaEnv.step()`, add a field to `RewardInputs`, and use it in
`compute_reward`.

## Tests

```bash
pytest
```

The tests cover the reward function, frame stacking, metrics, replay buffer and config loading. They
do not need CARLA or a GPU.

## Credits

Based on Sentdex's "Self-driving cars with Carla and Python" tutorial series. This project
restructures and extends that code.
