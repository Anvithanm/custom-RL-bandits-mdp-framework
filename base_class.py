"""
Abstract base classes for the MDP framework.
Defines the core interfaces that all environments and agents must implement.

Author: Anvitha Hiriadka
Date: 09/19/2025
"""
#Importing necessary libraries
from abc import ABC, abstractmethod
from typing import Tuple


class Environment(ABC):
    """
    Abstract base class for all RL environments.
    An environment represents the world that the agent interacts with.
    It will provide methods to reset the environment and take actions.
    """
    
    @abstractmethod
    def reset(self) -> int:
        """
        Reset the environment to its initial state.
        Returns:
            int: The initial state
        """
        pass
    
    @abstractmethod
    def step(self, action: int) -> Tuple[int, float, bool]:
        """
        Execute one time step within the environment.
        Args:
            action (int): The action to be taken
            
        Returns:
            Tuple[int, float, bool]: A tuple containing:
                - next_state: The state after taking the action
                - reward: The reward received for the action
                - done: Whether the episode has ended
        """
        pass
    
    @abstractmethod
    def get_action_space_size(self) -> int:
        """
        Get the number of possible actions in this environment.
        Returns:
            int: Number of possible actions
        """
        pass


class Agent(ABC):
    """
    Abstract base class for all RL agents.
    An agent represents the learner/decision maker that interacts with the environment.
    It must be able to select actions and learn from experiences.
    """
    
    @abstractmethod
    def select_action(self, state: int) -> int:
        """
        Select an action given the current state.
        
        Args:
            state (int): The current state
            
        Returns:
            int: The selected action
        """
        pass
    
    @abstractmethod
    def update(self, state: int, action: int, reward: float, next_state: int):
        """
        Update the agent's internal state based on experience.
        
        Args:
            state (int): The previous state
            action (int): The action that was taken
            reward (float): The reward received
            next_state (int): The resulting state
        """
        pass
    
    @abstractmethod
    def reset(self):
        """
        Reset the agent to its initial state.
        This is called at the beginning of each episode.
        """
        pass