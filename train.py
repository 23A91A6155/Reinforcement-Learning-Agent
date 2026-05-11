import argparse
import os
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from environment import DoublePendulumEnv

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--timesteps', type=int, default=200000)
    parser.add_argument('--reward_type', type=str, default='shaped', choices=['baseline', 'shaped'])
    parser.add_argument('--save_path', type=str, default='models/ppo_model.zip')
    args = parser.parse_args()

    # Create directories if they don't exist
    os.makedirs('logs', exist_ok=True)
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)

    # Initialize environment
    env = DoublePendulumEnv(reward_type=args.reward_type)
    
    # Wrap environment with Monitor to save logs
    log_dir = f"logs/{args.reward_type}_reward"
    os.makedirs(log_dir, exist_ok=True)
    env = Monitor(env, log_dir)

    # Create PPO agent
    model = PPO('MlpPolicy', env, verbose=1)

    # Train
    print(f"Starting training with {args.reward_type} reward for {args.timesteps} timesteps...")
    model.learn(total_timesteps=args.timesteps)

    # Save model
    model.save(args.save_path)
    print(f"Model saved to {args.save_path}")

if __name__ == "__main__":
    main()
