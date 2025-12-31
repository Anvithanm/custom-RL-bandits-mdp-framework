"""
Main script 
This script runs experiments with different agent configurations and creates plots.

Author: Anvitha Hiriadka
Date: 09/19/2025
"""

#Importing necessary libraries
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple

# Import our custom classes
from environments import MultiArmedBandit
from epsilon_greedy_agent import EpsilonGreedyAgent
from gradient_bandit_agent import GradientBanditAgent
from mdp_framework import MDPFramework


def mdp_average_performance(n_runs: int = 2000, n_steps: int = 1000, save_plot: bool = True):
    """
    Running experiments comparing different agents and plot results.
    
    This function tests multiple agent configurations and plots their performance:
    - Original epsilon-greedy agents (ε = 0, 0.01, 0.1)
    - New gradient bandit agents with different learning rates and baseline settings
    
    Args:
        n_runs (int): Number of independent runs for averaging
        n_steps (int): Number of steps per run
        save_plot (bool): Whether to save the plot to file
    """
    
    print("="*60)
    print(f"Configuration:")
    print(f"  Number of runs: {n_runs}")
    print(f"  Steps per run: {n_steps}")
    print(f"  Number of arms: 10")
    print()
    
    # Define all agents to test
    agents_config = [
        # Original epsilon-greedy agents
        ("ε = 0 (greedy)", EpsilonGreedyAgent(10, epsilon=0.0)),
        ("ε = 0.01", EpsilonGreedyAgent(10, epsilon=0.01)),
        ("ε = 0.1", EpsilonGreedyAgent(10, epsilon=0.1)),
        
        # New gradient bandit agents (as requested)
        ("Gradient α=0.1 (no baseline)", GradientBanditAgent(10, alpha=0.1, use_baseline=False)),
        ("Gradient α=0.4 (no baseline)", GradientBanditAgent(10, alpha=0.4, use_baseline=False)),
        ("Gradient α=0.1 (with baseline)", GradientBanditAgent(10, alpha=0.1, use_baseline=True)),
        ("Gradient α=0.4 (with baseline)", GradientBanditAgent(10, alpha=0.4, use_baseline=True)),
    ]
    
    # Colors for plotting (one for each agent)
    colors = ['green', 'red', 'blue', 'brown', 'orange', 'purple', 'pink']
    
    # Create subplot layout
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # Store results for analysis
    all_results = []
    
    # Test each agent configuration
    for i, (agent_name, agent) in enumerate(agents_config):
        print(f"\nTesting: {agent_name}")
        print("-" * 50)
        
        # Create a dummy environment (fresh ones will be created during experiment)
        dummy_env = MultiArmedBandit(n_arms=10)
        framework = MDPFramework(dummy_env, agent)
        
        # Run experiment
        avg_rewards, pct_optimal = framework.run_experiment(n_runs, n_steps)
        
        # Store results
        all_results.append({
            'name': agent_name,
            'avg_rewards': avg_rewards,
            'pct_optimal': pct_optimal,
            'final_reward': avg_rewards[-1],
            'final_optimal_pct': pct_optimal[-1]
        })
        
        # Plot results
        steps = np.arange(1, n_steps + 1)
        color = colors[i % len(colors)]
        
        ax1.plot(steps, avg_rewards, color=color, label=agent_name, linewidth=2, alpha=0.8)
        ax2.plot(steps, pct_optimal, color=color, label=agent_name, linewidth=2, alpha=0.8)
        
        print(f"Final performance:")
        print(f"  Average reward: {avg_rewards[-1]:.4f}")
        print(f"  % Optimal actions: {pct_optimal[-1]:.2f}%")
    
    # Format the plots
    format_plots(ax1, ax2, n_steps)
    
    # Save and show plot
    if save_plot:
        filename = 'final_result_visualization.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"\nPlot saved as: {filename}")
    
    plt.show()
    
    # Print final comparison
    print_final_comparison(all_results)
    
    return all_results


def format_plots(ax1, ax2, n_steps: int):
    """
    Args:
        ax1: Top subplot (average rewards)
        ax2: Bottom subplot (% optimal actions)
        n_steps: Number of steps for x-axis
    """
    # Top plot: Average Rewards
    ax1.set_xlabel('Steps', fontsize=12)
    ax1.set_ylabel('Average reward', fontsize=12)
    ax1.set_ylim(0, 1.5)
    ax1.set_xlim(1, n_steps)
    ax1.legend(loc='lower right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_title('Average Reward vs Steps', fontsize=14, fontweight='bold')
    
    # Bottom plot: % Optimal Actions
    ax2.set_xlabel('Steps', fontsize=12)
    ax2.set_ylabel('% Optimal action', fontsize=12)
    ax2.set_ylim(0, 100)
    ax2.set_xlim(1, n_steps)
    ax2.legend(loc='lower right', fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_title('% Optimal Action vs Steps', fontsize=14, fontweight='bold')
    
    plt.tight_layout()


def print_final_comparison(results: List[dict]):
    """
    Print a summary table of final performance for all agents.
    
    Args:
        results: List of result dictionaries from the experiment
    """
    print("\n" + "="*80)
    print("FINAL PERFORMANCE COMPARISON")
    print("="*80)
    print(f"{'Agent':<35} {'Avg Reward':<12} {'% Optimal':<12}")
    print("-" * 80)
    
    # Sort by final average reward (descending)
    sorted_results = sorted(results, key=lambda x: x['final_reward'], reverse=True)
    
    for result in sorted_results:
        name = result['name']
        reward = result['final_reward']
        optimal_pct = result['final_optimal_pct']
        print(f"{name:<35} {reward:<12.4f} {optimal_pct:<12.2f}")
    
    print("-" * 80)
    
    # Identify best performers
    best_reward = max(results, key=lambda x: x['final_reward'])
    best_optimal = max(results, key=lambda x: x['final_optimal_pct'])
    
    print(f"\nBest average reward: {best_reward['name']} ({best_reward['final_reward']:.4f})")
    print(f"Best % optimal: {best_optimal['name']} ({best_optimal['final_optimal_pct']:.2f}%)")

if __name__ == "__main__":
    """
    Main execution block
    """
    
    # Full experiment 
    print("*"*60)
    print("\n=== RUNNING FULL EXPERIMENT ===")
    print("*"*60)
    mdp_average_performance()
