# Cell: imports
import numpy as np
import matplotlib.pyplot as plt
from tqdm.notebook import trange
# Parameters
n_steps = 1000    # number of steps per walk
n_walks = 1000    # number of independent walks (ensemble)
p_right = 0.5     # prob step to +1 (simple symmetric)

# single trajectory example
rng = np.random.default_rng(42)
steps = rng.choice([1, -1], size=n_steps, p=[p_right, 1-p_right])
pos = np.cumsum(steps)  # position vs step index

plt.figure(figsize=(8,4))
plt.plot(pos, lw=0.7)
plt.xlabel('Step')
plt.ylabel('Position')
plt.title('One realization of 1D random walk (n_steps=%d)'%n_steps)
plt.grid(alpha=0.2)
plt.show()
# simulate ensemble
rng = np.random.default_rng(123)
steps = rng.choice([1, -1], size=(n_walks, n_steps), p=[p_right, 1-p_right])
positions = np.cumsum(steps, axis=1)  # shape (n_walks, n_steps)

# statistics vs time
mean_pos = positions.mean(axis=0)
var_pos = positions.var(axis=0)
msd = (positions**2).mean(axis=0)  # mean squared displacement

t = np.arange(1, n_steps+1)

plt.figure(figsize=(8,4))
plt.plot(t, mean_pos, label='mean position')
plt.plot(t, var_pos, label='variance')
plt.plot(t, msd, label='MSD')
plt.xlabel('Step')
plt.legend()
plt.title('Statistics vs step (ensemble size=%d)'%n_walks)
plt.grid(alpha=0.2)
plt.show()
# histogram of positions at final time
final_positions = positions[:, -1]

plt.figure(figsize=(8,4))
plt.hist(final_positions, bins=50, density=True, alpha=0.7)
plt.xlabel('Position at step %d' % n_steps)
plt.ylabel('Probability density')
plt.title('Histogram of final positions (n_walks=%d)'%n_walks)
plt.grid(alpha=0.2)
plt.show()

# Theoretical: for symmetric RW, <x>=0, Var(x)=n_steps*(step_size^2)
theoretical_mean = 0
theoretical_var = n_steps * 1  # step size ±1
print("Empirical mean: {:.4f}, theoretical mean: {:.4f}".format(final_positions.mean(), theoretical_mean))
print("Empirical var : {:.4f}, theoretical var : {:.4f}".format(final_positions.var(), theoretical_var))
