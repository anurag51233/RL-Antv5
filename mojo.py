import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import MultivariateNormal
import gymnasium as gym
import numpy as np


############################################
# Actor-Critic Network
############################################
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()

        self.actor = nn.Sequential(
            nn.Linear(state_dim, 1024), nn.Tanh(),
            nn.Linear(1024, 1024), nn.Tanh(),
            nn.Linear(1024, action_dim)
        )

        self.critic = nn.Sequential(
            nn.Linear(state_dim, 1024), nn.Tanh(),
            nn.Linear(1024, 1024), nn.Tanh(),
            nn.Linear(1024, 1)
        )

        self.action_var = torch.full((action_dim,), 0.25)

    def act(self, state):
        action_mean = self.actor(state)
        cov_mat = torch.diag_embed(self.action_var.to(state.device))
        dist = MultivariateNormal(action_mean, cov_mat)

        action = dist.sample()
        action_logprob = dist.log_prob(action)
        value = self.critic(state)

        return action, action_logprob, value

    def evaluate(self, states, actions):
        action_mean = self.actor(states)
        action_var = self.action_var.to(states.device).expand_as(action_mean)
        cov_mat = torch.diag_embed(action_var)

        dist = MultivariateNormal(action_mean, cov_mat)

        logprobs = dist.log_prob(actions)
        entropy = dist.entropy()
        values = self.critic(states)

        return logprobs, values.squeeze(-1), entropy

    def act_deterministic(self, state):
        with torch.no_grad():
            action = self.actor(state)
        return action   


############################################
# PPO Agent
############################################
class PPO:
    def __init__(self, state_dim, action_dim, lr_actor, lr_critic,
                 gamma, K_epochs, eps_clip, device):

        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.device = device

        self.buffer = {k: [] for k in
                       ['states', 'actions', 'logprobs', 'rewards', 'is_terminals']}

        self.policy = ActorCritic(state_dim, action_dim).to(device)
        self.policy_old = ActorCritic(state_dim, action_dim).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.optimizer = optim.Adam([
            {'params': self.policy.actor.parameters(), 'lr': lr_actor},
            {'params': self.policy.critic.parameters(), 'lr': lr_critic}
        ])

        self.mse_loss = nn.MSELoss()

    def select_action(self, state):
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            action, logprob, _ = self.policy_old.act(state)

        self.buffer['states'].append(state)
        self.buffer['actions'].append(action)
        self.buffer['logprobs'].append(logprob)

        return torch.clamp(action, -1, 1).cpu().numpy().flatten()

    def update(self):
        states = torch.cat(self.buffer['states']).to(self.device)
        actions = torch.cat(self.buffer['actions']).to(self.device)
        old_logprobs = torch.cat(self.buffer['logprobs']).to(self.device)

        # Compute discounted returns
        returns = []
        G = 0
        for reward, done in zip(reversed(self.buffer['rewards']),
                                reversed(self.buffer['is_terminals'])):
            if done:
                G = 0
            G = reward + self.gamma * G
            returns.insert(0, G)

        returns = torch.tensor(returns, dtype=torch.float32).to(self.device)
        returns = (returns - returns.mean()) / (returns.std() + 1e-7)

        for _ in range(self.K_epochs):
            logprobs, values, entropy = self.policy.evaluate(states, actions)

            ratios = torch.exp(logprobs - old_logprobs.detach())
            advantages = returns - values.detach()

            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip,
                                1 + self.eps_clip) * advantages

            loss = (
                -torch.min(surr1, surr2)
                + 0.5 * self.mse_loss(values, returns)
                - 0.01 * entropy.mean()
            )

            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()

        self.policy_old.load_state_dict(self.policy.state_dict())
        self.clear_buffer()

    def clear_buffer(self):
        for k in self.buffer:
            self.buffer[k].clear()

    def save(self, path):
        torch.save(self.policy_old.state_dict(), path)

    def load(self, path):
        if os.path.exists(path):
            self.policy_old.load_state_dict(torch.load(path,weights_only=True))
            self.policy.load_state_dict(torch.load(path,weights_only=True))
            print("Loaded existing weights")


############################################
# Training Loop
############################################
def train_ant():
    env = gym.make("Ant-v5", render_mode="human")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ppo = PPO(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.shape[0],
        lr_actor=1e-4,
        lr_critic=1e-3,
        gamma=0.99,
        K_epochs=80,
        eps_clip=0.2,
        device=device
    )

    max_steps = 10000
    update_timestep = 4000
    timestep = 0
    episode = 0

    while timestep < max_steps:
        state, _ = env.reset()
        ep_reward = 0

        for _ in range(10000):
            action = ppo.select_action(state)
            state, reward, terminated, truncated, _ = env.step(action)

            done = terminated or truncated
            ppo.buffer['rewards'].append(reward)
            ppo.buffer['is_terminals'].append(done)

            timestep += 1
            ep_reward += reward

            if timestep % update_timestep == 0:
                ppo.update()

            if done:
                break

        episode += 1
        if episode % 10 == 0:
            print(f"Episode {episode} | Reward: {ep_reward:.2f}")

    ppo.save("ppo_ant_weights.pth")
    env.close()

def test_ant(
    checkpoint_path="ppo_ant_weights.pth",
    num_episodes=5,
    render=True
):
    env = gym.make(
        "Ant-v5",
        render_mode="human",
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ppo = PPO(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.shape[0],
        lr_actor=3e-4,
        lr_critic=1e-3,
        gamma=0.99,
        K_epochs=80,
        eps_clip=0.2,
        device=device
    )

    # Load trained policy
    ppo.load(checkpoint_path)
    ppo.policy.eval()
    ppo.policy_old.eval()

    rewards = []

    for ep in range(num_episodes):
        state, _ = env.reset()
        ep_reward = 0

        while True:
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)

            # Deterministic action (mean of Gaussian)
            with torch.no_grad():
                action = ppo.policy_old.act_deterministic(state_tensor)

            action = torch.clamp(action, -1, 1).cpu().numpy().flatten()

            state, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward

            if terminated or truncated:
                break

        rewards.append(ep_reward)
        print(f"Test Episode {ep+1}: Reward = {ep_reward:.2f}")

    env.close()

    print("\n========== TEST SUMMARY ==========")
    print(f"Average Reward over {num_episodes} episodes: {np.mean(rewards):.2f}")


if __name__ == "__main__":
    # train_ant()

    test_ant(
        checkpoint_path="ppo_ant_weights.pth",
        num_episodes=10,
        render=True
    )
