"""
Implementations of RL environments.
Currently includes:
- Multi-armed bandit environment

Author: Anvitha Hiriadka
Date: 09/19/2025
"""
#Importing necessary libraries
import numpy as np
from typing import Tuple, Optional
from base_class import Environment


class MultiArmedBandit(Environment):
    """
    Multi-armed bandit environment.
    
    This is a RL problem where an agent must choose between k different
    actions (arms) repeatedly. Each arm has an unknown reward distribution,
    and the goal is to maximize total reward over time.
    
    In this implementation:
    - Each arm has a true value sampled from N(0,1)
    - Rewards are sampled from N(true_value, 1) when an arm is pulled
    - There are no states (In the Multi-armed bandit there is only one state)
    """
    #Initialize the multi-armed bandit.
    def __init__(self, n_arms: int = 10, seed: Optional[int] = None):
        """
        Initialize the multi-armed bandit.
        
        Args:
            n_arms (int): Number of arms (actions) available
            seed (Optional[int]): Random seed for reproducibility
        """
        if seed is not None:
            np.random.seed(seed)
        
        self.n_arms = n_arms
        
        # Sampling true action values from standard normal distribution
        self.true_values = np.random.normal(0, 1, n_arms)
        
        # The optimal action is the one with highest true value
        self.optimal_action = np.argmax(self.true_values)
        
        print(f"Created {n_arms}-armed bandit:")
        print(f"True values: {self.true_values}")
        print(f"Optimal action: {self.optimal_action} (value: {self.true_values[self.optimal_action]:.3f})")
        
    #Reset option (Not needed for bandit but required by interface)    
    def reset(self) -> int:
        """
        Reset the bandit environment.
        
        Since bandits have single state, this just returns a dummy state of 0.
        
        Returns:
            int: Always returns 0 (dummy state)
        """
        return 0
    
    def step(self, action: int) -> Tuple[int, float, bool]:
        """
        Pull an arm and get a reward.
        
        Args:
            action (int): Which arm to pull (0 to n_arms-1)
            
        Returns:
            Tuple[int, float, bool]: (next_state, reward, done)
                - next_state: Always 0 (stateless)
                - reward: Sampled from N(true_value, 1)
                - done: Always False (bandit seeting is non-episodic)
                
        Raises:
            ValueError: If action is not in valid range
        """
        if action < 0 or action >= self.n_arms:
            raise ValueError(f"Invalid action {action}. Must be in range [0, {self.n_arms-1}]")
        
        # Sample reward from normal distribution centered at true value
        reward = np.random.normal(self.true_values[action], 1.0)
        
        return 0, reward, False  # next_state=0, done=False
    
    def get_action_space_size(self) -> int:
        """
        Get the number of arms.
        
        Returns:
            int: Number of arms in this bandit
        """
        return self.n_arms
    
    def get_optimal_action(self) -> int:
        """
        Get the optimal action (for evaluation purposes).
        
        Returns:
            int: The action with highest expected reward
        """
        return self.optimal_action
    
    def get_true_values(self) -> np.ndarray:
        """
        Get the true action values (for debugging/analysis).
        
        Returns:
            np.ndarray: Array of true values for each arm
        """
        return self.true_values.copy()