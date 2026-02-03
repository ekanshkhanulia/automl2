import ConfigSpace
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from surrogate_model import SurrogateModel
from lccv import LCCV
from ipl import IPLExtrapolation

# Config
NUM_RUNS = 10
NUM_ITERATIONS = 100
MINIMAL_ANCHOR = 128
MAX_ANCHOR = 16000

# Load data
config_space = ConfigSpace.ConfigurationSpace.from_json('lcdb_config_space_knn.json')
#df = pd.read_csv('config_performances_dataset-6.csv')
#df = pd.read_csv('config_performances_dataset-11.csv')
df = pd.read_csv('config_performances_dataset-1457.csv')

# Train surrogate
surrogate = SurrogateModel(config_space)
surrogate.fit(df)

# Initialize methods
lccv = LCCV(surrogate, MINIMAL_ANCHOR, MAX_ANCHOR)
ipl = IPLExtrapolation(surrogate, MINIMAL_ANCHOR, MAX_ANCHOR)

# Run experiments
lccv_runs = []
ipl_runs = []

for run in range(NUM_RUNS):
    print(f"Run {run+1}/{NUM_RUNS}")
    
    lccv_history = []
    ipl_history = []
    lccv_best = None
    ipl_best = None
    
    for i in range(NUM_ITERATIONS):
        theta = dict(config_space.sample_configuration())
        
        # LCCV
        result = lccv.evaluate_model(lccv_best, theta)
        final = result[-1][1]
        if lccv_best is None or final < lccv_best:
            lccv_best = final
        lccv_history.append(lccv_best)
        
        # IPL
        result = ipl.evaluate_model(ipl_best, theta)
        final = result[-1][1]
        if ipl_best is None or final < ipl_best:
            ipl_best = final
        ipl_history.append(ipl_best)
    
    lccv_runs.append(lccv_history)
    ipl_runs.append(ipl_history)

# Calculate statistics
lccv_runs = np.array(lccv_runs)
ipl_runs = np.array(ipl_runs)

lccv_median = np.median(lccv_runs, axis=0)
lccv_q25 = np.percentile(lccv_runs, 25, axis=0)
lccv_q75 = np.percentile(lccv_runs, 75, axis=0)

ipl_median = np.median(ipl_runs, axis=0)
ipl_q25 = np.percentile(ipl_runs, 25, axis=0)
ipl_q75 = np.percentile(ipl_runs, 75, axis=0)

# Plot
x = np.arange(1, NUM_ITERATIONS + 1)

plt.figure(figsize=(10, 6))
plt.plot(x, lccv_median, label='LCCV (median)', color='blue', linewidth=2)
plt.fill_between(x, lccv_q25, lccv_q75, alpha=0.15, color='blue', label='LCCV (IQR)')

plt.plot(x, ipl_median, label='IPL (median)', color='red', linewidth=2)
plt.fill_between(x, ipl_q25, ipl_q75, alpha=0.15, color='red', label='IPL (IQR)')

plt.xlabel('Configurations Evaluated', fontsize=12)
plt.ylabel('Best Error So Far', fontsize=12)
plt.title('HPO Convergence: LCCV vs. IPL', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

print(f"\nFinal LCCV: {lccv_median[-1]:.6f}")
print(f"Final IPL: {ipl_median[-1]:.6f}")