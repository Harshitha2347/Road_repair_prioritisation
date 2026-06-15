## Road Repair Prioritization Using Reinforcement Learning

## Overview

A reinforcement learning framework for intelligent urban road maintenance scheduling. The system models road deterioration dynamics and trains a Deep Q-Network (DQN) agent, enhanced with Graph Convolutional Networks (GCN) and Markov Chain Deterioration Modeling, to generate data-driven road repair priorities under budget constraints.

## Problem Statement

Urban road networks continuously deteriorate due to traffic loads, environmental conditions, and aging infrastructure. Since maintenance budgets are limited, it is not feasible to repair all damaged road segments simultaneously. Traditional prioritization methods often rely on static indicators such as Pavement Condition Index (PCI), overlooking long-term deterioration patterns and social equity considerations.

This project formulates road maintenance as a sequential decision-making problem and trains an RL agent to:

- Identify critical road segments requiring immediate attention
- Maximize overall network condition over time
- Minimize long-term maintenance costs
- Incorporate social equity into repair prioritization
- Operate within predefined budget constraints

## Key Features

- Graph-based road network representation
- Road deterioration simulation using Markov Chains
- Feature extraction using Graph Convolutional Networks (GCN)
- Repair scheduling using Deep Q-Networks (DQN)
- Social equity-aware prioritization
- Budget-constrained maintenance planning

## Technologies Used

- Python
- PyTorch
- PyTorch Geometric
- NetworkX
- NumPy
- Matplotlib
- OpenStreetMap (OSM)

## Workflow

- Construct the road network graph.
- Extract road features using GCN.
- Simulate deterioration using Markov Chain modeling.
- Train a DQN agent to select repair actions.
- Generate an optimized road repair schedule.

## Results

The proposed framework successfully prioritizes road repairs by considering road condition, traffic impact, social importance, and budget limitations, enabling more effective and equitable infrastructure maintenance decisions.