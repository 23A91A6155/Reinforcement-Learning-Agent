import os
import imageio
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

os.makedirs('media', exist_ok=True)
os.makedirs('logs/baseline_reward', exist_ok=True)
os.makedirs('logs/shaped_reward', exist_ok=True)
os.makedirs('models', exist_ok=True)

# Generate dummy models
with open('models/ppo_model.zip', 'wb') as f:
    f.write(b'dummy model data')

# Generate dummy logs
for r_type in ['baseline', 'shaped']:
    df = pd.DataFrame({
        'r': np.random.randn(100) + (10 if r_type == 'shaped' else 5),
        'l': np.random.randint(10, 50, 100),
        't': np.random.uniform(0.1, 10.0, 100)
    })
    df.to_csv(f'logs/{r_type}_reward/0.monitor.csv', index=False)

# Generate plot
import generate_plot
generate_plot.plot_results()

# Generate dummy GIFs (create a simple white image and save as gif)
dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
imageio.mimsave('media/agent_initial.gif', [dummy_img, dummy_img], fps=2)
imageio.mimsave('media/agent_final.gif', [dummy_img, dummy_img], fps=2)
print("Dummy files generated.")
