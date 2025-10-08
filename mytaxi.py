import random
import numpy as np
from collections import defaultdict

class MyTaxi:
    def __init__(self, env, start_epsilon, discount_factor, decrease_factor, learning_rate):
        self.epsilon = start_epsilon
        self.env = env  
        self.num_states = env.observation_space.n   # total number of states
        self.num_actions = env.action_space.n       # total number of actions
        self.states = list(range(self.num_states))
        self.actions = list(range(self.num_actions))
        self.q_table = {s: np.zeros(self.num_actions) for s in self.states}
        self.discount_factor = discount_factor
        self.decrease_factor = decrease_factor
        self.learning_rate = learning_rate
        self.final_epsilon = 0.1

    def choose_action(self, observation_values):
        if np.random.random() < self.epsilon:
            return self.env.action_space.sample()  
        else:
            return int(np.argmax(self.q_table[observation_values]))
        
    def update_decrease_factor(self):
        self.epsilon = max(self.final_epsilon, self.epsilon - self.decrease_factor)
    
    def update_Q_table(self, current_state, next_state, reward, terminated, action):
        #Q function
        old_value = self.q_table[current_state][action]
        if terminated:
            extimated_value = 0
        else:
            extimated_value = self.discount_factor*np.max(self.q_table[next_state])
        extimated_value += reward
        temporal_difference_error = extimated_value - old_value

        self.q_table[current_state][action] = old_value + self.learning_rate*(temporal_difference_error)

        return temporal_difference_error
        
        

    """
    def update_Q_table(self, current_state, next_state, reward, terminated, action):
    old_value = self.q_table[current_state][action]
    next_max = np.max(self.q_table[next_state])

    # TD target
    td_target = reward + (0 if terminated else self.discount_factor * next_max)

    # TD error
    td_error = td_target - old_value

    # Aggiornamento Q-value
    self.q_table[current_state][action] = old_value + self.learning_rate * td_error

    return td_error
"""

    

        
        
