"""
Framework for running MDP experiments and collecting performance statistics.
This handles the interaction loop between agents and environments.

Author: Anvitha Hiriadka
Date: 09/19/2025
"""

import numpy as np
from typing import List, Tuple
from base_class import Environment, Agent


class MDPFramework:
    """
    Framework for running MDP experiments.
    
    This class coordinates the interaction between an agent and an environment,
    runs experiments, and collects performance statistics.
    """
    
    def __init__(self, environment: Environment, agent: Agent):
        """
        Initialize the MDP framework.
        
        Args:
            environment (Environment): The environment to interact with
            agent (Agent): The agent that will learn and act
        """
        self.environment = environment
        self.agent = agent
        
        print(f"Created MDP framework with:")
        print(f"  Environment: {type(environment).__name__}")
        print(f"  Agent: {type(agent).__name__}")
    
    def run_episode(self, max_steps: int = 1000) -> Tuple[List[float], List[bool]]:
        """
        Run a single episode of interaction between agent and environment.
        
        Args:
            max_steps (int): Maximum number of steps to run
            
        Returns:
            Tuple[List[float], List[bool]]: A tuple containing:
                - rewards: List of rewards received at each step
                - optimal_actions: List of booleans indicating if optimal action was taken
        """
        # Reset both environment and agent
        state = self.environment.reset()
        self.agent.reset()
        
        rewards = []
        optimal_actions = []
        
        for step in range(max_steps):
            # Agent selects action
            action = self.agent.select_action(state)
            
            # Environment processes action
            next_state, reward, done = self.environment.step(action)
            
            # Check if this was the optimal action (for bandits)
            if hasattr(self.environment, 'optimal_action'):
                optimal = (action == self.environment.optimal_action)
            else:
                optimal = False  # For environments where optimality isn't defined
            
            # Store results
            rewards.append(reward)
            optimal_actions.append(optimal)
            
            # Agent learns from experience
            self.agent.update(state, action, reward, next_state)
            
            # Check if episode is done
            if done:
                print(f"Episode terminated early at step {step + 1}")
                break
            
            # Move to next state
            state = next_state
        
        return rewards, optimal_actions
    
    def run_experiment(self, n_runs: int = 2000, n_steps: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run multiple independent episodes and compute average performance.
        
        Each run uses a fresh environment (with new random bandit values)
        but the same agent configuration.
        
        Args:
            n_runs (int): Number of independent runs
            n_steps (int): Number of steps per run
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: A tuple containing:
                - avg_rewards: Average reward at each step across all runs
                - pct_optimal: Percentage of times optimal action was taken at each step
        """
        print(f"Starting experiment with {n_runs} runs of {n_steps} steps each...")
        
        # Initialize arrays to store results
        all_rewards = np.zeros((n_runs, n_steps))
        all_optimal = np.zeros((n_runs, n_steps), dtype=bool)
        
        for run in range(n_runs):
            # Progress reporting
            if run % (n_runs // 10) == 0:
                progress = (run / n_runs) * 100
                print(f"Progress: {progress:.1f}% ({run}/{n_runs} runs completed)")
            
            # Create fresh environment for this run
            # This ensures each run has different true bandit values
            if hasattr(self.environment, '__class__'):
                # Create new instance of same environment type
                env_class = self.environment.__class__
                if hasattr(self.environment, 'n_arms'):
                    # For multi-armed bandit
                    fresh_env = env_class(n_arms=self.environment.n_arms)
                else:
                    # For other environments
                    fresh_env = env_class()
            else:
                fresh_env = self.environment
            
            # Create temporary framework with fresh environment
            temp_framework = MDPFramework(fresh_env, self.agent)
            
            # Run single episode
            rewards, optimal_actions = temp_framework.run_episode(n_steps)
            
            # Store results
            all_rewards[run, :] = rewards
            all_optimal[run, :] = optimal_actions
        
        print("Experiment completed! Computing averages...")
        
        # Compute averages across runs
        avg_rewards = np.mean(all_rewards, axis=0)
        pct_optimal = np.mean(all_optimal, axis=0) * 100  # Convert to percentage
        
        # Print summary statistics
        print(f"\nExperiment Summary:")
        print(f"  Final average reward: {avg_rewards[-1]:.4f}")
        print(f"  Final % optimal actions: {pct_optimal[-1]:.2f}%")
        print(f"  Best average reward: {np.max(avg_rewards):.4f}")
        print(f"  Best % optimal actions: {np.max(pct_optimal):.2f}%")
        
        return avg_rewards, pct_optimal
    
    