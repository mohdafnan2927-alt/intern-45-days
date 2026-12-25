import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy

# Create CartPole environment
env = gym.make("CartPole-v1")

# Create PPO agent
model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=0.0003,
    n_steps=2048
)

# Train the agent
print("Training started...")
model.learn(total_timesteps=50000)

# Save trained model
model.save("cartpole_ppo")

print("Training completed!")

# Evaluate the agent
eval_env = gym.make("CartPole-v1")

mean_reward, std_reward = evaluate_policy(
    model,
    eval_env,
    n_eval_episodes=10
)

print("Mean Reward:", mean_reward)
print("Standard Deviation:", std_reward)

env.close()
eval_env.close()
