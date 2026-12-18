

from pathlib import Path

import gymnasium as gym
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor


def main():
    root = Path(__file__).resolve().parent

    (root / "models").mkdir(exist_ok=True)
    (root / "results").mkdir(exist_ok=True)

    # Create environment
    env = Monitor(
        gym.make("CartPole-v1"),
        str(root / "results" / "training.monitor.csv")
    )

    # Build DQN model
    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=0.001,
        buffer_size=50_000,
        learning_starts=1_000,
        batch_size=64,
        gamma=0.99,
        target_update_interval=500,
        exploration_fraction=0.3,
        policy_kwargs={"net_arch": [48, 24]},
        seed=42,
        device="cpu",
        verbose=1,
    )

    print(model.policy)

    # Train and save model
    try:
        model.learn(total_timesteps=50_000, log_interval=20)
        model.save(root / "models" / "cartpole_dqn")

        print("Training completed. Model saved.")
    finally:
        env.close()


if __name__ == "__main__":
    main()