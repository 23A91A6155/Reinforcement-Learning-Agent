import argparse
import os
import imageio
from stable_baselines3 import PPO
from environment import DoublePendulumEnv

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='models/ppo_model.zip')
    args = parser.parse_args()

    os.makedirs('media', exist_ok=True)

    env = DoublePendulumEnv(reward_type='shaped')
    
    # Render loop parameters
    max_steps = 1000
    
    # Generate untrained agent GIF first (agent_initial.gif)
    print("Generating agent_initial.gif...")
    obs, _ = env.reset()
    frames_initial = []
    for _ in range(300): # Just 300 frames for initial
        action = env.action_space.sample() # Random action for initial
        obs, reward, done, truncated, info = env.step(action)
        frame = env.render(mode='rgb_array')
        if frame is not None:
            frames_initial.append(frame)
        if done or truncated:
            obs, _ = env.reset()
    
    if frames_initial:
        imageio.mimsave('media/agent_initial.gif', frames_initial, fps=60)
        print("Saved media/agent_initial.gif")

    # Load trained model
    print(f"Loading model from {args.model_path}...")
    if os.path.exists(args.model_path):
        model = PPO.load(args.model_path)
        
        print("Generating agent_final.gif...")
        obs, _ = env.reset()
        frames_final = []
        
        # Evaluate and render
        for _ in range(max_steps):
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            
            # Show on screen (may fail in headless Docker environments)
            try:
                env.render(mode='human')
            except Exception as e:
                pass
            
            # Capture frame for GIF
            frame = env.render(mode='rgb_array')
            if frame is not None:
                frames_final.append(frame)

            if done or truncated:
                obs, _ = env.reset()

        if frames_final:
            imageio.mimsave('media/agent_final.gif', frames_final, fps=60)
            print("Saved media/agent_final.gif")
            
    else:
        print(f"Model file {args.model_path} not found. Train the model first.")

    env.close()

if __name__ == "__main__":
    main()
