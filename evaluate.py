

from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN


def evaluate(env, episodes, model=None):
    scores = []

    for episode in range(episodes):
        seed = 100 + episode

        obs, _ = env.reset(seed=seed)
        env.action_space.seed(seed)

        done = False
        score = 0.0

        while not done:

            if model is None:
                action = env.action_space.sample()
            else:
                action, _ = model.predict(
                    obs, deterministic=True
                )
                action = int(action.item())

            obs, reward, terminated, truncated, _ = env.step(action)

            done = terminated or truncated
            score += reward

        scores.append(score)

    return scores


def main():
    root = Path(__file__).resolve().parent

    # Load trained model
    model = DQN.load(
        root / "models" / "cartpole_dqn.zip",
        device="cpu"
    )

    # Compare agents
    env = gym.make("CartPole-v1")

    try:
        random_scores = evaluate(env, 20)
        trained_scores = evaluate(env, 20, model)
    finally:
        env.close()

    print(f"Random agent: {np.mean(random_scores):.2f}")
    print(f"Trained agent: {np.mean(trained_scores):.2f}")

    # Visualize trained agent
    env = gym.make("CartPole-v1", render_mode="human")

    try:
        scores = evaluate(env, 3, model)
        print("Visual episode scores:", scores)
    finally:
        env.close()


if __name__ == "__main__":
    main()