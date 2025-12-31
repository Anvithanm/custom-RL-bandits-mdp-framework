# Custom Reinforcement Learning Framework: Bandit Algorithms & Policy Gradient Methods

This project implements a custom Markov Decision Process (MDP) framework from scratch and uses it to study multi-armed bandit algorithms

Objectives:

- Building a MDP framework without relying on external RL libraries

- Implementing ε-greedy agents.

- Implementing gradient bandit agents (policy gradient methods).

- Analyze how learning rate and baseline usage affect policy-gradient performance

---
## Repositary Structure
```
.
├── base_class.py               # Abstract base classes for Environment and Agent
├── environments.py             # Multi-armed bandit environment implementation
├── epsilon_greedy_agent.py     # ε-greedy agent implementation
├── gradient_bandit_agent.py    # Gradient bandit agent implementation
├── mdp_framework.py            # Core MDP experiment framework
├── experiment_runner.py        # Script to run experiments and generate plots
├── final_result_visualization.png  # Plot comparing all agents
├── Final_result_logs.png           # Logs/console snapshot from experiment run
```
---
## Algorithms Implemented
1. ε-Greedy Agent

Action selection via ε-greedy exploration

Incremental update of action-value estimates

Baseline comparison from Sutton & Barto

2. Gradient Bandit Agent (Policy Gradient)

Learns action preferences instead of action values

Uses softmax policy

Supports:

With and without baseline (average reward)

Multiple learning rates (α = 0.1, 0.4)

---
Experiments

The following configurations are evaluated:

Baseline Reproduction

ε = 0.1

ε = 0.01

ε = 0

Gradient Bandit Extensions

No baseline, α = 0.1

No baseline, α = 0.4

With baseline, α = 0.1

With baseline, α = 0.4

---

## Components & Code
### 1. Base Classes
Defines abstract interfaces for agents and environments.
*base_class.py*

### 2. Environment
Implements the multi-armed bandit setup, generating random action-value functions and rewards.
*environments.py*

### 3. Epsilon-Greedy Agent
Implements ε-greedy action selection with incremental action-value updates.
*epsilon_greedy_agent.py*

### 4. Gradient Bandit Agent
Implements policy gradient methods for bandits:

Learns preferences instead of action values.

Uses softmax distribution for action selection.

Supports optional baseline (average reward).
*gradient_bandit_agent.py*

### 5. MDP Framework
Coordinates interaction between agent and environment, runs episodes, and computes averages across runs.
*mdp_framework.py*

### 6. Experiment Runner
Main driver script:

Runs experiments with both ε-greedy and gradient bandit agents.

Produces reproduction of Figure 2.2 with extra curves.

Saves results as PNGs.
*experiment_runner.py*

---
## Results

Running experiment_runner.py produces performance plots:

Reproduced Figure 2.2 from Sutton & Barto material with Extra Curves

Top Panel: Average reward vs. steps

Bottom Panel: % Optimal action vs. steps

The gradient bandit agents show distinct learning dynamics depending on learning rate and baseline usage, matching the behavior described in Sutton & Barto.

### Latest Results from the Latest Execution
![Result_Visualization](https://github.com/Anvithanm/neu-self-improve-ai/blob/main/week_02/MDP_Framework_Assingment/final_result_visualization.png)
*Execution Logs Snapshot*
![Execution Logs Snapshot](https://github.com/Anvithanm/neu-self-improve-ai/blob/main/week_02/MDP_Framework_Assingment/Final_result_logs.png)

---
## How to Run

- Clone the repo.

- Install requirements (Python = 3.12, numpy, matplotlib) or run requirements.txt.

- Run the experiment:
```bash
python experiment_runner.py
```

Check generated plot: final_result_visualization.png.

---
## Key Learnings

- Building an MDP framework from scratch provides deep insight into RL fundamentals

- ε-greedy methods are simple yet strong baselines

- Gradient bandit methods are powerful but sensitive to:

    - Learning rate

    - Baseline choice

- Baselines significantly reduce variance in policy-gradient learning

---
## References

Sutton, R. S., & Barto, A. G. (2018). Reinforcement Learning: An Introduction (2nd edition)
