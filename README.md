# CartPole DQN - Deep Reinforcement Learning

## Overview
This project implements a Deep Q-Network agent
that learns to balance a pole on a moving cart using
the Gymnasium CartPole-v1 environment.

The project demonstrates reinforcement learning,
neural networks, model training, performance evaluation,
and data visualization.


## Neural Network Architecture
| Layer | Neurons | Activation |
|---|---:|---|
| Input | 4 | - |
| Hidden Layer 1 | 48 | ReLU |
| Hidden Layer 2 | 24 | ReLU |
| Output | 2 | Linear |


## Training Configuration
| Parameter | Value |
|---|---:|
| Algorithm | DQN |
| Learning Rate | 0.001 |
| Replay Buffer Size | 50,000 |
| Batch Size | 64 |
| Discount Factor | 0.99 |
| Training Timesteps | 50,000 |
| Random Seed | 42 |
| Device | CPU |


## Evaluation Results
Both agents were evaluated over 20 episodes
using the same initial environment seeds.

| Agent | Average Reward |
|---|---:|
| Random Agent | 27.65 |
| Trained DQN Agent | 121.00 |

The trained agent achieved approximately 4.38 times
the average reward of the random agent, representing
a 337.6% performance improvement.

The results demonstrate successful learning, although
the agent has not yet reached maximum performance.

## Training Performance
![Training Performance](results/training_rewards.png)


## Installation
Create a virtual environment:
python -m venv .venv
Activate the environment on Windows:
.\.venv\Scripts\Activate.ps1
Install dependencies:
python -m pip install -r requirements.txt


### Train the Model
python train.py


### Evaluate the Model
python evaluate.py


### Generate Training Chart
python plot_results.py


## Skills Demonstrated
- Deep Reinforcement Learning
- Deep Q-Networks
- Neural Network Architecture
- Experience Replay
- Epsilon-Greedy Exploration
- Model Training and Evaluation
- Performance Visualization


## Future Improvements
- Hyperparameter optimization
- Training for more timesteps
- Comparing DQN with PPO
- Evaluating performance over more episodes and seeds
