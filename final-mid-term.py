import gymnasium as gym
import numpy as np
import random
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


# ============================================================
# Deep Q-Network
# ============================================================

class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()

        self.fc1 = nn.Linear(state_size, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, action_size)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


# ============================================================
# DQN Agent
# ============================================================

class DQNAgent:

    def __init__(self, state_size, action_size):

        self.state_size = state_size
        self.action_size = action_size

        # Hyperparameters
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = 0.001
        self.batch_size = 64

        # Replay memory
        self.memory = deque(maxlen=10000)

        # Networks
        self.model = DQN(state_size, action_size)
        self.target_model = DQN(state_size, action_size)

        self.update_target()

        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate
        )

    def update_target(self):
        self.target_model.load_state_dict(
            self.model.state_dict()
        )

    def remember(self, state, action, reward, next_state, done):

        self.memory.append(
            (state, action, reward, next_state, done)
        )

    def act(self, state):

        if random.random() < self.epsilon:
            return random.randrange(self.action_size)

        state = torch.FloatTensor(state).unsqueeze(0)

        with torch.no_grad():
            q_values = self.model(state)

        return torch.argmax(q_values).item()

    def replay(self):

        if len(self.memory) < self.batch_size:
            return

        minibatch = random.sample(
            self.memory,
            self.batch_size
        )

        states, actions, rewards, next_states, dones = zip(*minibatch)

        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions).unsqueeze(1)
        rewards = torch.FloatTensor(rewards).unsqueeze(1)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(dones).unsqueeze(1)

        # Current Q-values
        current_q = self.model(states).gather(1, actions)

        # Target Q-values
        with torch.no_grad():
            max_next_q = self.target_model(next_states).max(1)[0].unsqueeze(1)
            target_q = rewards + self.gamma * max_next_q * (1 - dones)

        loss = F.mse_loss(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay


# ============================================================
# Training Function
# ============================================================

def train_dqn(num_episodes=500):

    env = gym.make("CartPole-v1")

    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n

    agent = DQNAgent(state_size, action_size)

    scores = []

    for episode in range(1, num_episodes + 1):

        # Compatible with Gym and Gymnasium
        reset_result = env.reset()

        if isinstance(reset_result, tuple):
            state = reset_result[0]
        else:
            state = reset_result

        total_reward = 0

        for _ in range(500):

            action = agent.act(state)

            step_result = env.step(action)

            if len(step_result) == 5:
                next_state, reward, terminated, truncated, _ = step_result
                done = terminated or truncated
            else:
                next_state, reward, done, _ = step_result

            agent.remember(
                state,
                action,
                reward,
                next_state,
                float(done)
            )

            agent.replay()

            state = next_state
            total_reward += reward

            if done:
                break

        scores.append(total_reward)

        if episode % 10 == 0:
            agent.update_target()

        avg_score = np.mean(scores[-100:])

        print(
            f"Episode {episode:3d} | "
            f"Score: {total_reward:5.1f} | "
            f"Average: {avg_score:6.2f} | "
            f"Epsilon: {agent.epsilon:.3f}"
        )

        if avg_score >= 195 and episode >= 100:
            print("\nEnvironment Solved!")
            print(f"Solved in Episode {episode}")
            break

    env.close()

    return scores


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    scores = train_dqn(500)

    print("\nTraining Finished")
    print("Final Average Score:", np.mean(scores[-100:]))