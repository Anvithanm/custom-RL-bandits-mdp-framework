"""
Implementation of the gradient bandit agent using policy gradient methods.
This agent learns numerical preferences for each action and selects actions 
according to a softmax distribution over these preferences.

Author: Anvitha Hiriadka
Date: 09/19/2025
"""

#Importing necessary libraries
import numpy as np
from base_class import Agent


class GradientBanditAgent(Agent):
    """
    Gradient bandit agent using policy gradient learning.
    
    Instead of estimating action values, this agent learns numerical preferences
    for each action. Actions are selected according to a softmax distribution
    over these preferences.
    
    The preferences are updated using gradient ascent to maximize expected reward:
    - For the chosen action: H_t+1(A_t) = H_t(A_t) + α(R_t - B_t)(1 - π_t(A_t))
    - For other actions: H_t+1(a) = H_t(a) - α(R_t - B_t)π_t(a)
    
    Where:
    - H_t(a) is the preference for action a at time t
    - α is the learning rate
    - R_t is the reward at time t
    - B_t is the baseline (usually average reward so far)
    - π_t(a) is the probability of selecting action a at time t
    """
    
    def __init__(self, n_arms: int, alpha: float = 0.1, use_baseline: bool = True):
        """
        Initialize the gradient bandit algorithm agent.
        
        Args:
            n_arms (int): Number of actions available
            alpha (float): Learning rate for gradient updates
            use_baseline (bool): Whether to use reward baseline for variance reduction
        """
        self.n_arms = n_arms
        self.alpha = alpha
        self.use_baseline = use_baseline
        
        print(f"Created gradient bandit agent:")
        print(f"  Number of arms: {n_arms}")
        print(f"  Learning rate (α): {alpha}")
        print(f"  Use baseline: {use_baseline}")
        
        self.reset()
    
    def reset(self):
        """
        Reset the agent's internal state.
        
        Initializes:
        - Action preferences to zero (all actions equally likely initially)
        - Baseline (average reward) to zero
        - Step counter = 0 and cumulative reward = 0.0 (used to compute baseline if enabled).
        """
        self.preferences = np.zeros(self.n_arms)
        self.baseline = 0.0
        self.step_count = 0
        self.reward_sum = 0.0
        
        print("Agent reset - preferences and baseline initialized")
        print(f"Initial action probabilities: {self.get_action_probabilities()}")
    
    def get_action_probabilities(self) -> np.ndarray:
        """
        Compute softmax probabilities from current preferences.
        
        Uses the softmax function: π(a) = exp(H(a)) / Σ_b exp(H(b))
        
        For numerical stability, we subtract the maximum preference before
        computing the exponentials.
        
        All probabilities are strictly positive and sum to 1.
        
        Returns:
            np.ndarray: Probability distribution over actions
        """
        # Subtract max for numerical stability
        exp_prefs = np.exp(self.preferences - np.max(self.preferences))
        probabilities = exp_prefs / np.sum(exp_prefs)
        
        return probabilities
    
    def select_action(self, state: int) -> int:
        """
        Sample an action according to the current policy (softmax probabilities).
        
        Args:
            state (int): Current state (ignored for bandits)
            
        Returns:
            int: Selected action
        """
        probabilities = self.get_action_probabilities()
        action = np.random.choice(self.n_arms, p=probabilities)
        
        return action
    
    def update(self, state: int, action: int, reward: float, next_state: int):
        """
        Update action preferences using gradient ascent.
        
        The gradient of expected reward with respect to preferences leads to
        the policy gradient update rule.
        
        Args:
            state (int): Previous state (ignored for bandits)
            action (int): Action that was taken
            reward (float): Reward received
            next_state (int): Resulting state (ignored for bandits)
        """
        self.step_count += 1
        self.reward_sum += reward
        
        # Update baseline (average reward so far)
        if self.use_baseline:
            self.baseline = self.reward_sum / self.step_count
        else:
            self.baseline = 0.0
        
        # Get current action probabilities
        probabilities = self.get_action_probabilities()
        
        # Compute the "reward prediction error"
        reward_minus_baseline = reward - self.baseline
        
        # Update preferences for all actions
        for a in range(self.n_arms):
            if a == action:
                # Chosen action: increase preference if reward > baseline
                self.preferences[a] += self.alpha * reward_minus_baseline * (1 - probabilities[a])
            else:
                # Non-chosen actions: decrease preference if reward > baseline
                self.preferences[a] -= self.alpha * reward_minus_baseline * probabilities[a]
        
    
    def get_preferences(self) -> np.ndarray:
        """
        Get current action preferences (for analysis/debugging).
        
        Returns:
            np.ndarray: Copy of current preferences
        """
        return self.preferences.copy()
    
    def get_baseline(self) -> float:
        """
        Get current baseline value.
        
        Returns:
            float: Current baseline (average reward)
        """
        return self.baseline
    
    def get_most_preferred_action(self) -> int:
        """
        Get the action with highest preference.
        
        Returns:
            int: Action with highest preference
        """
        return np.argmax(self.preferences)
    
    def get_step_count(self) -> int:
        """
        Get the number of steps taken.
        
        Returns:
            int: Number of update steps
        """
        return self.step_count