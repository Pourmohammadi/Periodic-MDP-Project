# Periodic MDP

This repository contains the Python code used to generate the numerical examples for the ECSE 506 term project on periodic Markov decision processes.

The project includes two examples:

1. A periodic inventory management problem.
2. A periodic IoT remote-estimation problem.

The inventory example solves both:

- a periodic inventory model using phase-sweep value iteration and phase-sweep policy iteration;
- a homogeneous high-demand case using standard time-homogeneous value iteration and policy iteration.

The IoT example solves a periodic remote-estimation model using phase-sweep value iteration and phase-sweep policy iteration.

## Files

- `inventory_problem.py`  
  Solves the periodic inventory management problem and the homogeneous high-demand inventory case. It prints convergence information and generates value-function and policy-function plots.

- `iot_problem.py`  
  Solves the periodic IoT remote-estimation problem. It prints convergence information and generates phase-dependent value-function and policy-function plots.

- `requirements.txt`  
  Lists the Python packages required to run the code.

## Installation

Clone the repository

Install the required packages:

```bash
pip install -r requirements.txt
```

## Running the inventory example

This script prints the convergence results for:

- periodic phase-sweep value iteration,
- periodic phase-sweep policy iteration,
- homogeneous high-demand value iteration,
- homogeneous high-demand policy iteration.

It also generates the following plots:

- `inventory_value_comparison_vi.png`
- `inventory_policy_comparison_vi.png`
- `inventory_value_comparison_pi.png`
- `inventory_policy_comparison_pi.png`

## Running the IoT example

This script prints the convergence results for:

- phase-sweep value iteration,
- phase-sweep policy iteration.

It also generates the following plots:

- `iot_value_vi.png`
- `iot_policy_vi.png`
- `iot_value_pi.png`
- `iot_policy_pi.png`