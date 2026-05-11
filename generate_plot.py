import pandas as pd
import matplotlib.pyplot as plt
import os
from stable_baselines3.common.results_plotter import load_results, ts2xy

def plot_results():
    plt.figure(figsize=(10, 5))
    
    for reward_type in ['baseline', 'shaped']:
        log_dir = f"logs/{reward_type}_reward"
        if os.path.exists(log_dir):
            df = load_results(log_dir)
            if not df.empty:
                x, y = ts2xy(df, 'timesteps')
                # smooth the curve using rolling mean
                y_smoothed = pd.Series(y).rolling(window=10, min_periods=1).mean()
                plt.plot(x, y_smoothed, label=f"{reward_type.capitalize()} Reward")

    plt.title('Training Progress: Baseline vs Shaped Reward')
    plt.xlabel('Timesteps')
    plt.ylabel('Mean Reward')
    plt.legend()
    plt.grid(True)
    plt.savefig('reward_comparison.png')
    print("Saved reward_comparison.png")

if __name__ == "__main__":
    plot_results()
