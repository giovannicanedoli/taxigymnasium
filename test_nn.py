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


env = gym.make("Taxi-v3", render_mode="human")

model = keras.models.load_model("my_model.keras")
keras.utils.set_random_seed(812)

N_STATES = env.observation_space.n
N_OUTPUTS = env.action_space.n

def one_hot(state, n_states):
    vec = np.zeros(n_states)
    vec[state] = 1.0
    return vec

#Test the model
N_TEST_EPISODES = 100
total_rewards = []
for episode in range(N_TEST_EPISODES):
    state, info = env.reset()
    state = one_hot(state, N_STATES)
    done = False
    total_reward = 0
    while not done:
        Q_values = model.predict(state[np.newaxis], verbose=0)
        action = np.argmax(Q_values[0])
        next_state, reward, terminated, truncated, info = env.step(action)
        next_state = one_hot(next_state, N_STATES)
        done = terminated or truncated
        total_reward += reward
        state = next_state
    total_rewards.append(total_reward)
    print(f"Episode {episode + 1}: Total Reward: {total_reward}")
