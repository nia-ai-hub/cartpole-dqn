import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
results = root / "results"

# Read training rewards
with (results / "training.monitor.csv").open(
    newline="", encoding="utf-8"
) as file:
    next(file)
    rewards = np.array([
        float(row["r"]) for row in csv.DictReader(file)
    ])

if len(rewards) == 0:
    raise ValueError("No completed episodes found.")

# Moving average
window = min(20, len(rewards))

mean_rewards = np.convolve(
    rewards,
    np.ones(window) / window,
    mode="valid"
)

# Plot
plt.figure(figsize=(10, 5))

plt.plot(
    np.arange(1, len(rewards) + 1),
    rewards,
    alpha=0.3,
    label="Episode Reward"
)

plt.plot(
    np.arange(window, len(rewards) + 1),
    mean_rewards,
    linewidth=2,
    label="Moving Average"
)

plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title("CartPole DQN Training Performance")

plt.grid(alpha=0.2)
plt.legend()
plt.tight_layout()

plt.savefig(
    results / "training_rewards.png",
    dpi=200
)

plt.close()
print("Chart saved successfully!")