# Architecture

```
configs/default.yaml ──► config.py ──► Config (typed dataclasses)
                                          │
      ┌───────────────────┬───────────────┼────────────────┬──────────────┐
      ▼                   ▼               ▼                ▼              ▼
 environment.py      observation.py   agent.py         training.py    evaluation.py
 CarlaEnv            resize/gray/     DQNAgent         Trainer        fixed-seed run
 (synchronous)       frame stack      ├ models.py      run_training   + metrics.py
 uses reward.py                       └ replay_buffer
```

## Data flow in one training step

1. The agent picks an action: the best Q-value with probability `1 - epsilon`, otherwise a random one.
2. `CarlaEnv.step()` applies throttle and steering, then calls `world.tick()`. The simulator advances
   exactly `fixed_delta_seconds` and the matching camera frame, collision and lane events are collected.
3. The frame is shrunk (and made grayscale) and added to a stack of the last N frames. That stack is
   the observation, so the network can see motion.
4. `reward.py` scores the step from speed, distance driven, lane offset, lane invasions and steering change.
5. The environment reports `terminated` (crash) and `truncated` (time limit) separately.
   The replay buffer stores only `terminated`, so a time-out does not teach the agent that the future is worthless.
6. Every `train_every_steps` steps the agent samples a minibatch and takes one gradient step towards the
   target `r + gamma * Q_target(s', argmax_a Q_online(s', a))` (Double DQN).
7. After each episode epsilon decays, and every `target_update_every_episodes` episodes the target network
   copies the online weights. Metrics go to TensorBoard under `logs/<run>/`, next to a copy of the config.

## Module responsibilities

| Module | Responsibility |
|---|---|
| `config.py` | All settings, YAML loading, `--set key=value` overrides, validation |
| `reward.py` | The reward function: the place to put your own logic |
| `environment.py` | Everything that talks to CARLA: synchronous stepping, sensors, NPCs, weather, towns, cleanup |
| `observation.py` | Resize, grayscale and frame stacking |
| `models.py` | Q-network architectures (`cnn_64x3`, `xception`) with an optional dueling head |
| `replay_buffer.py` | Experience memory |
| `agent.py` | Acting, Double DQN learning step, target sync, save/load |
| `training.py` | Episode loop, logging, checkpoints |
| `metrics.py` | Per-episode results and summary statistics (collision rate, events per km) |
| `evaluation.py` | Greedy driving on fixed seeds, writes a JSON report |
| `cli.py` | Command-line entry points |

## Determinism

The simulator is synchronous and acting and learning share one loop, so the ratio of environment
steps to gradient steps is identical on every machine. Spawn points, weather and traffic are drawn
from seeded random generators. Exact bit-for-bit repeatability is still not guaranteed
(GPU kernels, CARLA physics), but results should vary far less between runs than in an
asynchronous, multi-threaded setup.
