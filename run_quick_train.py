import os
import sys

# We will just run train.py with arguments
# We will just run train.py with arguments
os.system('python train.py --timesteps 1000 --reward_type baseline')
os.system('python train.py --timesteps 1000 --reward_type shaped')

import generate_plot
generate_plot.plot_results()

os.system('python evaluate.py')
