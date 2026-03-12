from ppo import Args, Agent
import torch
import gymnasium as gym
import numpy as np
import time

FPS = 100
FRAME_TIME = 1.0 / FPS


args = Args()
env = gym.make_vec(args.env_id, num_envs=1, vectorization_mode="sync", render_mode="human", frame_skip=5)
agent = Agent(env)
agent.load_state_dict(torch.load("ppo_agent.pth",weights_only=True))

device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
agent.to(device)


with torch.no_grad():
    for episode in range(args.num_eval_episodes):
        obs, _ = env.reset()
        done = False
        episode_reward = 0
        for step in range(args.num_steps*5):
            # while not done:
            env.render()
            if step % 5 == 0:
                action, _, _, _ = agent.get_action(torch.from_numpy(obs).to(device, dtype=torch.float))
                obs, reward, done, _, _ = env.step(action.cpu().numpy())
                print("reward", reward)
                episode_reward += reward
            # time.sleep(FRAME_TIME)
        print(f"Episode {episode} reward: {episode_reward}")

env.close()
