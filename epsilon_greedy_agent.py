"""
Implementation of the epsilon-greedy agent for multi-armed bandits.
This is the fundamental exploration strategies in reinforcement learning.
It balances exploration and exploitation by choosing,
a random action with probability epsilon, and the greedy action otherwise.

Author: Anvitha Hiriadka
Date: 09/19/2025
"""
#Importing necessary libraries
import numpy as np
from typing import Optional
from base_class import Agent


class EpsilonGreedyAgent(Agent):
    """
    Epsilon-greedy agent for multi-armed bandits.
    
    This agent uses the epsilon-greedy strategy:
    - With probability epsilon: choose a random action (exploration)
    - With probability (1-epsilon): choose the action with highest estimated value (exploitation)
    
    The agent maintains Q-values (action-value estimates) which are updated using
    either sample averaging or a constant step size.
    """
    
    def __init__(self, n_arms: int, epsilon: float = 0.1, alpha: Optional[float] = None):
        """
        Initialize the epsilon-greedy agent.
        
        Args:
            n_arms (int): Number of actions available
            epsilon (float): Exploration probability (0 = pure greedy, 1 = pure random)
            alpha (Optional[float]): Learning rate. If None, use sample averaging
        """
        self.n_arms = n_arms
        self.epsilon = epsilon
        self.alpha = alpha
        
        print(f"Created epsilon-greedy agent:")
        print(f"  Number of arms: {n_arms}")
        print(f"  Epsilon: {epsilon}")
        print(f"  Learning rate: {'sample average' if alpha is None else alpha}")
        
        self.reset()
    
    def reset(self):
        """
        Reset the agent's internal state.
        
        This initializes:
        - Q-values to zero (optimistic initial values could be used instead)
        - Action counts to zero
        - Step counter to zero
        """
        self.q_values = np.zeros(self.n_arms)
        self.action_counts = np.zeros(self.n_arms, dtype=int)
        self.step_count = 0
        
        print("Agent reset - Q-values and counts initialized to zero")
    
    def select_action(self, state: int) -> int:
        """
        Select an action using epsilon-greedy strategy.
        
        Args:
            state (int): Current state (ignored for bandits)
            The state argument is ignored because the bandit problem has only one state.
        Returns:
            int: Selected action
        """
        if np.random.random() < self.epsilon:
            # Exploration: choose random action
            action = np.random.randint(self.n_arms)
        else:
            # Exploitation: choose action with highest Q-value
            # In case of ties, np.argmax returns the first occurrence
            action = np.argmax(self.q_values)
        
        return action
    
    def update(self, state: int, action: int, reward: float, next_state: int):
        """
        Update Q-values based on received reward.
        
        Uses the incremental update rule:
        Q(a) = Q(a) + step_size * (reward - Q(a))

        Where:
            - step_size (α): is the step size (1/n for sample averaging, or a constant if provided)
        
        Args:
            state (int): Previous state (ignored for bandits)
            action (int): Action that was taken
            reward (float): Reward received
            next_state (int): Resulting state (ignored for bandits)
        """
        self.action_counts[action] += 1
        self.step_count += 1
        
        # Determine step size
        if self.alpha is None:
            # Sample averaging: step size = 1/n where n is number of times action was taken
            step_size = 1.0 / self.action_counts[action]
        else:
            # Constant step size
            step_size = self.alpha
        
        # Update Q-value using incremental update rule
        old_q = self.q_values[action]
        self.q_values[action] += step_size * (reward - self.q_values[action])
        
    
    def get_q_values(self) -> np.ndarray:
        """
        Get current Q-values (for analysis/debugging).
        
        Returns:
            np.ndarray: Copy of current Q-values
        """
        return self.q_values.copy()
    
    def get_action_counts(self) -> np.ndarray:
        """
        Get action counts (for analysis/debugging).
        
        Returns:
            np.ndarray: Copy of action counts
        """
        return self.action_counts.copy()
    
    def get_greedy_action(self) -> int:
        """
        Get the currently greedy action (highest Q-value).
        
        Returns:
            int: Action with highest estimated value
        """
        return np.argmax(self.q_values)