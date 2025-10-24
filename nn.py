import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow import keras
import gymnasium as gym
from tqdm import tqdm
from collections import deque
#from utils import *
from tensorflow.keras import layers
from matplotlib import pyplot as plt

keras.utils.set_random_seed(812)

env = gym.make("Taxi-v3")

N_STATES = env.observation_space.n
N_OUTPUTS = env.action_space.n
N_EPISODES = 10000
MAX_SIZE=1000
replay_buffer = deque(maxlen=MAX_SIZE)
min_epsilon=0.1
discount_rate = 0.9
decrease_epsilon=0.9999
epsilon_decay=0.0001
learning_rate=0.005
batch_size=64
MAX_STEPS = 300 # Maximum steps per episode
prev = -1000
rolling_length = 100
epsilon=1.0

# DEBUG
rewards = []
episode_lengths = []
training_errors = []

neurons=200
model = Sequential([
    layers.Input(shape=(N_STATES,)),
    layers.Dense(neurons, activation='relu'),
    layers.Dense(N_OUTPUTS)
])

model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss='mse')

def choose_action(agent, state, env, epsilon):
    if np.random.random() <= epsilon:
        return env.action_space.sample()
    else:
        state = np.array(state)
        Q_values = agent.predict(state[np.newaxis,:], verbose=0)
        return np.argmax(Q_values[0])


def append_to_buffer(buffer, current_state, next_state, reward, done, action):
    buffer.append((current_state, next_state, reward, done, action))

def extract_batch(replay_buffer, batch_size):
    indices = np.random.randint(len(replay_buffer), size=batch_size)
    batch = [replay_buffer[index] for index in indices]
    return batch

def training_step(model, batch, discount_rate):
    targets = []
    states = np.array([t[0] for t in batch])
    next_states = np.array([t[1] for t in batch])
    rewards = np.array([t[2] for t in batch])
    done = np.array([t[3] for t in batch])
    actions = np.array([t[4] for t in batch])
   
    Q_values = model.predict(states, verbose=0)
    Q_values_next = model.predict(next_states, verbose=0)

    for i in range(len(batch)):
        target = rewards[i]
        if not done[i]:
            target += discount_rate * np.amax(Q_values_next[i])
        Q_values[i][actions[i]] = target
        targets.append(Q_values[i])

    targets = np.array(targets)
    
    history = model.fit(states, targets, epochs=1, verbose=0, batch_size=len(batch))
    return history.history["loss"][0]   

def get_moving_avgs(arr, window, convolution_mode):
    """Compute moving average to smooth noisy data."""
    return np.convolve(
        np.array(arr).flatten(),
        np.ones(window),
        mode=convolution_mode
    ) / window

def one_hot(state, n_states):
    vec = np.zeros(n_states)
    vec[state] = 1.0
    return vec

for episode in tqdm(range(N_EPISODES)):
    observed_state = env.reset()
    observed_state = observed_state[0]  # in case of env.reset() which returns (obs, info)
    observed_state = one_hot(observed_state, N_STATES)
    episode_reward = 0
    
    done = False
    step = 0
    for step in range(MAX_STEPS):

        action = choose_action(model, observed_state, env, epsilon)
        next_state, reward, terminated, truncated, info = env.step(action)
        next_state = one_hot(next_state, N_STATES)
        append_to_buffer(replay_buffer, observed_state, next_state, reward, terminated, action)
        
        observed_state = next_state
        episode_reward += reward
        step += 1

        done = terminated or truncated
        

        if done:
            break
    if len(replay_buffer) >= batch_size:
        batch = extract_batch(replay_buffer, batch_size)
        error = training_step(model, batch, discount_rate)
        training_errors.append(error)   
    
    epsilon = epsilon*decrease_epsilon
    episode_lengths.append(step)
    rewards.append(episode_reward)
    prev = max(prev, episode_reward)
    


    #epsilon = max(1-episode/500, min_epsilon)   # uniformly decrease epsilon

model.save("my_model.keras")

print(f"max reward {prev}")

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

axs[2].set_title(f"Training Error")
training_error_moving_average = get_moving_avgs(training_errors, rolling_length, "same")
axs[2].plot(range(len(training_error_moving_average)), training_error_moving_average)
axs[2].set_ylabel("TD Error")
axs[2].set_xlabel("Step")

plt.tight_layout()
plt.savefig(f"training_plot{learning_rate}_{N_EPISODES}_{neurons}.png")

print(f"Max reward achieved: {max(rewards)}")
