# Architecture

```
configs/default.yaml ──► config.py ──► Config (typed dataclasses)
                                          │
        ┌─────────────────────────────────┼───────────────────────────┐
        ▼                                 ▼                           ▼
  environment.py                      agent.py                   training.py
  CarlaEnv: reset/step/close          DQNAgent                   run_training()
  uses reward.py                      ├─ models.py (Q-network)   ├─ main thread: act in CARLA,
                                      └─ replay_buffer.py        │   store transitions
                                                                 └─ BackgroundTrainer thread:
                                                                     agent.train_step() in a loop
```

## Data flow in one training episode

1. `CarlaEnv.reset()` spawns the car, a front RGB camera and (after the car settles) a collision sensor.
2. For every step the agent picks an action: the best Q-value with probability `1 - epsilon`, otherwise a random one.
3. `CarlaEnv.step()` applies throttle and steering, then returns the next frame, the reward from
   `reward.py`, and whether the episode ended (collision or time limit).
4. The transition goes into the replay buffer.
5. Meanwhile the background thread samples minibatches and updates the online network towards the
   Bellman target `r + gamma * max Q_target(s', a')`.
6. At the end of every `target_update_every_episodes` episodes the target network copies the online weights.
7. Epsilon decays after each episode. Rewards and loss are written to TensorBoard under `logs/`.

## Module responsibilities

| Module | Responsibility |
|---|---|
| `config.py` | All settings, YAML loading, `--set key=value` overrides, validation |
| `reward.py` | The reward function: the place to put your own logic |
| `environment.py` | Everything that talks to CARLA (spawning, sensors, cleanup) |
| `models.py` | Q-network architectures (`xception`, `cnn_64x3`) |
| `replay_buffer.py` | Thread-safe experience memory |
| `agent.py` | Acting, learning step, target sync, save/load |
| `training.py` | Episode loop, background trainer, logging, checkpoints |
| `evaluation.py` | Greedy driving with a saved model |
| `cli.py` | Command-line entry points |

## Concurrency

The environment loop and the trainer share the Keras models, so `DQNAgent` guards them with a lock.
Acting waits briefly while a training step runs. The replay buffer has its own lock.
