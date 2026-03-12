import ale_py           # <-- THIS LINE IS CRITICAL
import gymnasium as gym
from torchrl.envs import TransformedEnv, Compose, ObservationNorm, DoubleToFloat, StepCounter

# Create our training environment - a cart with a pole that needs balancing
env = gym.make("CarRacing-v3", render_mode="rgb_array", lap_complete_percent=0.95, domain_randomize=False, continuous=False)


# for i in gym.envs.registry.keys():
#     print(i)
# Reset environment to start a new episode
# observation: what the agent can "see" - cart position, velocity, pole angle, etc.
# info: extra debugging information (usually not needed for basic learning)
observation, info = env.reset()
# print(f"Starting observation: {observation}")

# Example output: [ 0.01234567 -0.00987654  0.02345678  0.01456789]
# [cart_position, cart_velocity, pole_angle, pole_angular_velocity]


# mod_env = TransformedEnv(
#     env,
#     Compose(
#         # normalize observations
#         ObservationNorm(in_keys=["observation"]),
#         DoubleToFloat(),
#         StepCounter(),
#     ),
# )


total_reward = 0
STEPS_COUNT = 100

# while STEPS_COUNT:
action = env.action_space.sample()
print(f"action: {action}")
observation, reward, terminated, truncated, info = env.step(action)


#in_keys
print(f"Obs shape: {observation.shape}")
# print(f"observation: {observation}")
print(f"action shape: {env.action_space}")
print(f"action taken: {action}")
#type of observation
print(f"type of observation: {type(observation)}")
# reward: +1 for each step the pole stays upright
# terminated: True if pole falls too far (agent failed)
# truncated: True if we hit the time limit (500 steps)

# rollout = env.rollout(3)
# print("rollout of three steps:", rollout)
# print("Shape of the rollout TensorDict:", rollout.batch_size)
total_reward += reward

# if terminated or truncated:
# print(f"terminated{terminated} and truncated{truncated}")

STEPS_COUNT -= 1
if STEPS_COUNT == 0:
    observation, info = env.reset()
    STEPS_COUNT = 100
    # episode_over = terminated or truncated
    print(f"Episode finished! Total reward: {total_reward}")
    total_reward = 0.0

env.close()
