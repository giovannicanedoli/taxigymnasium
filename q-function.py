import gymnasium as gym
from mytaxi import MyTaxi
import numpy as np
from matplotlib import pyplot as plt
from tqdm import tqdm


def get_moving_avgs(arr, window, convolution_mode):
    """Compute moving average to smooth noisy data."""
    return np.convolve(
        np.array(arr).flatten(),
        np.ones(window),
        mode=convolution_mode
    ) / window

start_epsilon = 1.0
discount_factor = 0.9
decrease_factor = 0.5
learning_rate = 0.01
n_episodes = 130000
rolling_length = 500

env = gym.make("Taxi-v3")
agent = MyTaxi(env, start_epsilon, discount_factor, decrease_factor, learning_rate)

# --- Storage for results ---
rewards = []
episode_lengths = []
training_errors = []


# --- Training Loop ---
for episode in tqdm(range(n_episodes)):
    obs, info = env.reset()
    done = False
    total_reward = 0
    steps = 0

    while not done:
        action = agent.choose_action(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)

        # update agent
        td_error = agent.update_Q_table(obs, next_obs, reward, terminated, action)
        agent.update_decrease_factor()

        # store metrics
        training_errors.append(td_error)
        total_reward += reward
        steps += 1

        obs = next_obs
        done = terminated or truncated

    rewards.append(total_reward)
    episode_lengths.append(steps)

    if (episode + 1) % 5000 == 0:
        print(f"Episode {episode+1}: avg reward {np.mean(rewards[-5000:]):.2f}")


env.close()


# --- PLOTTING (AFTER TRAINING) ---
fig, axs = plt.subplots(ncols=3, figsize=(12, 5))

axs[0].set_title("Episode rewards")
reward_moving_average = get_moving_avgs(rewards, rolling_length, "valid")
axs[0].plot(range(len(reward_moving_average)), reward_moving_average)
axs[0].set_ylabel("Average Reward")
axs[0].set_xlabel("Episode")

axs[1].set_title("Episode lengths")
length_moving_average = get_moving_avgs(episode_lengths, rolling_length, "valid")
axs[1].plot(range(len(length_moving_average)), length_moving_average)
axs[1].set_ylabel("Average Episode Length")
axs[1].set_xlabel("Episode")

axs[2].set_title("Training Error")
training_error_moving_average = get_moving_avgs(training_errors, rolling_length, "same")
axs[2].plot(range(len(training_error_moving_average)), training_error_moving_average)
axs[2].set_ylabel("TD Error")
axs[2].set_xlabel("Step")

plt.tight_layout()
plt.savefig("training_plot.png")

print(f"Max reward achieved: {max(rewards)}")


# Test the trained agent
def test_agent(agent, env, num_episodes=1000):
    """Test agent performance without learning or exploration."""
    total_rewards = []

    # Temporarily disable exploration for testing
    old_epsilon = agent.epsilon
    agent.epsilon = 0.0  # Pure exploitation

    for _ in range(num_episodes):
        obs, info = env.reset()
        episode_reward = 0
        done = False

        while not done:
            action = agent.choose_action(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            done = terminated or truncated

        total_rewards.append(episode_reward)

    # Restore original epsilon
    agent.epsilon = old_epsilon

    win_rate = np.mean(np.array(total_rewards) > 0)
    average_reward = np.mean(total_rewards)

    print(f"Test Results over {num_episodes} episodes:")
    print(f"Win Rate: {win_rate:.1%}")
    print(f"Average Reward: {average_reward:.3f}")
    print(f"Standard Deviation: {np.std(total_rewards):.3f}")

env = gym.make("Taxi-v3", render_mode="human")

# Test your agent
test_agent(agent, env)
