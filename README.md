# Double Inverted Pendulum RL Environment

This project implements a custom 2D physics-based Double Inverted Pendulum reinforcement learning environment using `pymunk` and `pygame`. It trains a PPO agent using `stable-baselines3` and is fully containerized using Docker.

### Environment Design

The environment is designed using `pymunk` for 2D rigid body physics simulation.
- **Cart**: A box shape sliding on a track.
- **Poles**: Two box shapes, Pole 1 attached to the cart, Pole 2 attached to Pole 1.
- **Joints**: 
  - A `GrooveJoint` connects the cart to the track, restricting its movement to the horizontal axis.
  - A `PivotJoint` connects Pole 1 to the cart.
  - A `PivotJoint` connects Pole 2 to Pole 1.
- **Track**: A static horizontal line segment.
- **Physics System**: `pymunk.Space` manages gravity and collisions. The `step()` function advances the simulation by applying a horizontal force to the cart and calling `space.step(dt)`.

### Reward Function Design

The environment provides two types of reward functions:

- **Baseline Reward**: Rewards the agent purely based on the upright position of the poles.
  - Formula: `cos(theta1) + cos(theta2)`
  - This mathematically ensures the highest reward is achieved when the poles are vertical (angle = 0) and penalizes the agent naturally as the poles fall over.

- **Shaped Reward**: Builds on the baseline reward by adding carefully engineered penalties to encourage stability.
  - Mathematical Reasoning & Penalties:
    1. **Upright bonus**: `cos(theta1) + cos(theta2)`
    2. **Center penalty**: `-0.1 * abs(x)` (Encourages the cart to stay near the center of the track)
    3. **Angular velocity penalty**: `-0.01 * (abs(omega1) + abs(omega2))` (Dampens erratic swinging motions)
    4. **Action magnitude penalty**: `-0.001 * (action^2)` (Discourages overly aggressive force applications)
  - Reward Shaping Rationale: The penalties help guide the agent towards a stable, upright, and centered state rather than merely finding a policy that violently oscillates to keep the poles up briefly.

### How to Run

Follow these commands to build the container, run the training, and evaluate the trained model:

1. **Build the Docker image**:
   ```bash
   docker-compose build
   ```

2. **Run training**:
   ```bash
   docker-compose run train
   ```
   *(This will run `train.py --timesteps 200000` and save the model to `models/ppo_model.zip`)*

3. **Run evaluation**:
   ```bash
   docker-compose run evaluate
   ```
   *(This will load the model, evaluate it, render using Pygame, and save GIFs to the `media/` folder)*
