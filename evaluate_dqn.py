import pandas as pd
import geopandas as gpd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from road_repair_env import RoadRepairEnv
from dqn_agent import DQNAgent
import torch
import random
import os
from collections import defaultdict

def get_valid_actions(env, state):
    """Get valid actions based on budget constraints"""
    valid_actions = []
    for i in range(env.num_roads):
        if i not in env.repaired and env.remaining_budget >= env.df.iloc[i]['repair_cost']:
            valid_actions.append(i)
    return valid_actions

def evaluate_agent_comprehensive(agent, env, num_episodes=20, strategy_name="DQN"):
    """Comprehensive evaluation of the agent"""
    print(f"Evaluating {strategy_name} agent over {num_episodes} episodes...\n")
    
    episode_data = []
    
    for episode in range(num_episodes):
        print(f"Episode {episode+1}/{num_episodes} running...", flush=True)
        state = env.reset()
        state_flat = state.flatten()
        total_reward = 0
        step = 0
        budget_used = 0
        repair_sequence = []
        
        # Safety step limit to avoid infinite loops
        MAX_STEPS_PER_EPISODE = env.max_steps if hasattr(env, "max_steps") else 200

        while step < MAX_STEPS_PER_EPISODE:
            valid_actions = get_valid_actions(env, state)
            
            if not valid_actions:
                print("No valid actions left, ending episode.")
                break
            
            # Use greedy policy (no exploration)
            old_epsilon = agent.epsilon
            agent.epsilon = 0.0
            action = agent.act(state_flat, valid_actions)
            agent.epsilon = old_epsilon
            
            segment_info = {
                'index': action,
                'name': env.df.iloc[action]['name'],
                'damage_level': env.df.iloc[action]['damage_level'],
                'traffic': env.df.iloc[action]['traffic'],
                'repair_cost': env.df.iloc[action]['repair_cost'],
                'priority_score': env.df.iloc[action]['priority_score'],
                'social_weight': env.df.iloc[action]['social_weight']
            }
            
            next_state, reward, done, _ = env.step(action)
            next_state_flat = next_state.flatten()
            
            repair_sequence.append(segment_info)
            state_flat = next_state_flat
            total_reward += reward
            budget_used += segment_info['repair_cost']
            step += 1

            if step % 10 == 0:
                print(f"Step {step}: Reward={reward:.2f}, Budget Remaining={env.remaining_budget:.2f}", flush=True)
            
            if done:
                print("Episode ended (done=True).")
                break

        episode_data.append({
            'episode': episode,
            'total_reward': total_reward,
            'steps': step,
            'budget_used': budget_used,
            'budget_remaining': env.remaining_budget,
            'segments_repaired': len(repair_sequence),
            'repair_sequence': repair_sequence
        })

        print(f"Episode {episode+1} finished: Total Reward={total_reward:.2f}, Steps={step}, Repairs={len(repair_sequence)}\n", flush=True)
    
    return episode_data

def analyze_repair_patterns(episode_data, strategy_name):
    """Analyze repair patterns and preferences"""
    print(f"\nAnalyzing repair patterns for {strategy_name}...")
    
    all_repairs = []
    for episode in episode_data:
        for repair in episode['repair_sequence']:
            all_repairs.append(repair)
    
    if not all_repairs:
        print("No repairs made in any episode")
        return
    
    repair_df = pd.DataFrame(all_repairs)
    
    print(f"\n{strategy_name} Repair Analysis:")
    print(f"Total repairs across all episodes: {len(all_repairs)}")
    print(f"Average repairs per episode: {len(all_repairs) / len(episode_data):.2f}")
    
    print(f"\nDamage Level Distribution:")
    print(f"Mean damage level: {repair_df['damage_level'].mean():.3f}")
    print(f"Std damage level: {repair_df['damage_level'].std():.3f}")
    
    print(f"\nTraffic Distribution:")
    print(f"Mean traffic: {repair_df['traffic'].mean():.0f}")
    print(f"Std traffic: {repair_df['traffic'].std():.0f}")
    
    print(f"\nCost Distribution:")
    print(f"Mean repair cost: {repair_df['repair_cost'].mean():.2f}")
    print(f"Std repair cost: {repair_df['repair_cost'].std():.2f}")
    
    print(f"\nPriority Score Distribution:")
    print(f"Mean priority score: {repair_df['priority_score'].mean():.2f}")
    print(f"Std priority score: {repair_df['priority_score'].std():.2f}")
    
    return repair_df

def plot_evaluation_results(episode_data, strategy_name):
    """Plot comprehensive evaluation results"""
    rewards = [ep['total_reward'] for ep in episode_data]
    steps = [ep['steps'] for ep in episode_data]
    budget_used = [ep['budget_used'] for ep in episode_data]
    segments = [ep['segments_repaired'] for ep in episode_data]
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'{strategy_name} Evaluation Results', fontsize=16)
    
    axes[0, 0].hist(rewards, bins=20, alpha=0.7, edgecolor='black')
    axes[0, 0].set_title('Episode Rewards Distribution')
    axes[0, 0].set_xlabel('Total Reward')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].axvline(np.mean(rewards), color='red', linestyle='--', label=f'Mean: {np.mean(rewards):.2f}')
    axes[0, 0].legend()
    
    axes[0, 1].hist(steps, bins=20, alpha=0.7, edgecolor='black', color='orange')
    axes[0, 1].set_title('Episode Length Distribution')
    axes[0, 1].set_xlabel('Steps')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].axvline(np.mean(steps), color='red', linestyle='--', label=f'Mean: {np.mean(steps):.2f}')
    axes[0, 1].legend()
    
    axes[0, 2].hist(budget_used, bins=20, alpha=0.7, edgecolor='black', color='green')
    axes[0, 2].set_title('Budget Usage Distribution')
    axes[0, 2].set_xlabel('Budget Used')
    axes[0, 2].set_ylabel('Frequency')
    axes[0, 2].axvline(np.mean(budget_used), color='red', linestyle='--', label=f'Mean: {np.mean(budget_used):.2f}')
    axes[0, 2].legend()
    
    axes[1, 0].hist(segments, bins=20, alpha=0.7, edgecolor='black', color='purple')
    axes[1, 0].set_title('Segments Repaired Distribution')
    axes[1, 0].set_xlabel('Segments Repaired')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].axvline(np.mean(segments), color='red', linestyle='--', label=f'Mean: {np.mean(segments):.2f}')
    axes[1, 0].legend()
    
    axes[1, 1].scatter(steps, rewards, alpha=0.6)
    axes[1, 1].set_title('Reward vs Steps')
    axes[1, 1].set_xlabel('Steps')
    axes[1, 1].set_ylabel('Total Reward')
    
    efficiency = [r/b if b > 0 else 0 for r, b in zip(rewards, budget_used)]
    axes[1, 2].hist(efficiency, bins=20, alpha=0.7, edgecolor='black', color='brown')
    axes[1, 2].set_title('Budget Efficiency (Reward/Budget)')
    axes[1, 2].set_xlabel('Efficiency')
    axes[1, 2].set_ylabel('Frequency')
    axes[1, 2].axvline(np.mean(efficiency), color='red', linestyle='--', label=f'Mean: {np.mean(efficiency):.3f}')
    axes[1, 2].legend()
    
    plt.tight_layout()
    plt.savefig(f'{strategy_name.lower()}_evaluation.png', dpi=300, bbox_inches='tight')
    plt.show()

def compare_strategies_detailed():
    """Compare DQN vs other strategies in detail"""
    print("Running detailed strategy comparison...")
    
    df = gpd.read_file("coimbatore_road_preprocessed.geojson")
    df = df.to_crs(epsg=3857)
    
    strategies = {}
    
    print("\nEvaluating Random Strategy...")
    env = RoadRepairEnv(df, max_steps=10, budget=50000)
    state_size = env.observation_space.shape[0] * env.observation_space.shape[1]
    action_size = env.action_space.n
    random_agent = DQNAgent(state_size=state_size, action_size=action_size, epsilon=1.0)
    strategies['Random'] = evaluate_agent_comprehensive(random_agent, env, num_episodes=20, strategy_name="Random")
    
    print("\nEvaluating Greedy Strategy...")
    strategies['Greedy'] = evaluate_greedy_strategy(df, num_episodes=20)
    
    print("\nEvaluating DQN Strategy...")
    dqn_agent = DQNAgent(state_size=state_size, action_size=action_size, epsilon=0.0)
    
    model_paths = ["dqn_model_final.pth", "dqn_model_episode_900.pth", "dqn_model_episode_800.pth"]
    model_loaded = False
    
    for model_path in model_paths:
        if os.path.exists(model_path):
            dqn_agent.load_model(model_path)
            model_loaded = True
            print(f"Loaded DQN model from {model_path}")
            break
    
    if model_loaded:
        strategies['DQN'] = evaluate_agent_comprehensive(dqn_agent, env, num_episodes=20, strategy_name="DQN")
    else:
        print("No trained DQN model found, skipping DQN evaluation")
    
    for strategy_name, episode_data in strategies.items():
        print(f"\n{'='*50}")
        print(f"STRATEGY: {strategy_name}")
        print(f"{'='*50}")
        
        rewards = [ep['total_reward'] for ep in episode_data]
        steps = [ep['steps'] for ep in episode_data]
        segments = [ep['segments_repaired'] for ep in episode_data]
        
        print(f"Average Reward: {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
        print(f"Average Steps: {np.mean(steps):.2f} ± {np.std(steps):.2f}")
        print(f"Average Segments: {np.mean(segments):.2f} ± {np.std(segments):.2f}")
        
        plot_evaluation_results(episode_data, strategy_name)
        
        repair_df = analyze_repair_patterns(episode_data, strategy_name)
    
    plot_strategy_comparison(strategies)
    
    return strategies

def evaluate_greedy_strategy(df, num_episodes=20):
    """Evaluate greedy strategy (highest priority first) safely like Random"""
    episode_data = []
    
    for episode in range(num_episodes):
        env = RoadRepairEnv(df, max_steps=30, budget=100000)
        state = env.reset()
        total_reward = 0
        step = 0
        budget_used = 0
        repair_sequence = []
        
        available_segments = df.copy().sort_values('priority_score', ascending=False)
        
        while True:
            valid_actions = get_valid_actions(env, state)
            if not valid_actions or step >= 30:
                break
            
            # Pick the highest priority valid action
            action = None
            for idx in available_segments.index:
                if idx in valid_actions:
                    action = idx
                    break
            
            if action is None:
                break
            
            segment_info = {
                'index': action,
                'name': env.df.iloc[action]['name'],
                'damage_level': env.df.iloc[action]['damage_level'],
                'traffic': env.df.iloc[action]['traffic'],
                'repair_cost': env.df.iloc[action]['repair_cost'],
                'priority_score': env.df.iloc[action]['priority_score'],
                'social_weight': env.df.iloc[action]['social_weight']
            }
            
            next_state, reward, done, _ = env.step(action)
            repair_sequence.append(segment_info)
            total_reward += reward
            budget_used += segment_info['repair_cost']
            state = next_state
            step += 1
            
            if done:
                break
        
        episode_data.append({
            'episode': episode,
            'total_reward': total_reward,
            'steps': step,
            'budget_used': budget_used,
            'budget_remaining': env.remaining_budget,
            'segments_repaired': len(repair_sequence),
            'repair_sequence': repair_sequence
        })
        
        print(f"Greedy Episode {episode+1}/{num_episodes} finished: Total Reward={total_reward:.2f}, Steps={step}, Repairs={len(repair_sequence)}")
    
    return episode_data

def plot_strategy_comparison(strategies):
    """Single comprehensive plot comparing all strategies side-by-side"""
    strategy_names = list(strategies.keys())
    
    # Extract metrics
    rewards = {name: [ep['total_reward'] for ep in data] for name, data in strategies.items()}
    steps = {name: [ep['steps'] for ep in data] for name, data in strategies.items()}
    segments = {name: [ep['segments_repaired'] for ep in data] for name, data in strategies.items()}
    budget_used = {name: [ep['budget_used'] for ep in data] for name, data in strategies.items()}
    
    # Calculate efficiency metrics
    efficiency = {name: [r/b if b > 0 else 0 for r, b in zip(rewards[name], budget_used[name])] 
                  for name in strategy_names}
    budget_util = {name: [b/100000*100 for b in budget_used[name]] for name in strategy_names}
    
    # Create single comprehensive plot
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Strategy Comparison: Random vs Greedy vs DQN', fontsize=18, fontweight='bold')
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']  # Red, Teal, Blue
    x = np.arange(len(strategy_names))
    width = 0.25
    
    # 1. Performance Metrics Comparison (Top Left)
    avg_rewards = [np.mean(rewards[name]) for name in strategy_names]
    avg_segments = [np.mean(segments[name]) for name in strategy_names]
    avg_efficiency = [np.mean(efficiency[name]) for name in strategy_names]
    
    # Normalize for better visualization
    max_reward = max(avg_rewards)
    max_segments = max(avg_segments)
    max_efficiency = max(avg_efficiency)
    
    bars1 = ax1.bar(x - width, [r/max_reward*100 for r in avg_rewards], width, 
                    label='Reward (normalized)', color=colors[0], alpha=0.8)
    bars2 = ax1.bar(x, [s/max_segments*100 for s in avg_segments], width, 
                    label='Segments (normalized)', color=colors[1], alpha=0.8)
    bars3 = ax1.bar(x + width, [e/max_efficiency*100 for e in avg_efficiency], width, 
                    label='Efficiency (normalized)', color=colors[2], alpha=0.8)
    
    ax1.set_title('Performance Metrics (Normalized to 100)', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Strategy', fontsize=12)
    ax1.set_ylabel('Normalized Performance (%)', fontsize=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(strategy_names, fontsize=11)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, (bar1, bar2, bar3) in enumerate(zip(bars1, bars2, bars3)):
        ax1.text(bar1.get_x() + bar1.get_width()/2, bar1.get_height() + 1, 
                f'{avg_rewards[i]:.0f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        ax1.text(bar2.get_x() + bar2.get_width()/2, bar2.get_height() + 1, 
                f'{avg_segments[i]:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        ax1.text(bar3.get_x() + bar3.get_width()/2, bar3.get_height() + 1, 
                f'{avg_efficiency[i]:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # 2. Strategy Behavior Scatter (Top Right)
    for i, name in enumerate(strategy_names):
        ax2.scatter(steps[name], rewards[name], alpha=0.7, s=60, label=name, 
                   color=colors[i], edgecolors='black', linewidth=0.5)
    
    ax2.set_title('Strategy Behavior: Reward vs Episode Length', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Episode Length (Steps)', fontsize=12)
    ax2.set_ylabel('Total Reward', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # 3. Budget Analysis (Bottom Left)
    avg_budget_util = [np.mean(budget_util[name]) for name in strategy_names]
    bars = ax3.bar(x, avg_budget_util, color=colors, alpha=0.8, edgecolor='black', linewidth=1)
    
    ax3.set_title('Budget Utilization', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Strategy', fontsize=12)
    ax3.set_ylabel('Budget Used (%)', fontsize=12)
    ax3.set_xticks(x)
    ax3.set_xticklabels(strategy_names, fontsize=11)
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(0, 100)
    
    # Add percentage labels
    for bar, util in zip(bars, avg_budget_util):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'{util:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 4. Performance Summary Table (Bottom Right)
    ax4.axis('off')
    
    # Create summary data
    summary_data = []
    for i, name in enumerate(strategy_names):
        cv_reward = np.std(rewards[name])/np.mean(rewards[name]) if np.mean(rewards[name]) > 0 else 0
        summary_data.append([
            name,
            f"{avg_rewards[i]:.0f}",
            f"{avg_segments[i]:.1f}",
            f"{avg_efficiency[i]:.3f}",
            f"{avg_budget_util[i]:.1f}%",
            f"{cv_reward:.3f}"
        ])
    
    table = ax4.table(cellText=summary_data,
                     colLabels=['Strategy', 'Avg Reward', 'Avg Segments', 'Efficiency', 'Budget Used', 'Consistency (CV)'],
                     cellLoc='center',
                     loc='center',
                     colWidths=[0.15, 0.15, 0.15, 0.15, 0.15, 0.15])
    
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2)
    
    # Style the table
    for i in range(len(strategy_names) + 1):
        for j in range(6):
            if i == 0:  # Header row
                table[(i, j)].set_facecolor('#4ECDC4')
                table[(i, j)].set_text_props(weight='bold', color='white')
            else:  # Data rows
                table[(i, j)].set_facecolor(colors[(i-1) % len(colors)])
                table[(i, j)].set_alpha(0.3)
    
    ax4.set_title('Performance Summary', fontsize=14, fontweight='bold', pad=20)
    
    # Add overall winner text
    best_reward_idx = np.argmax(avg_rewards)
    best_efficiency_idx = np.argmax(avg_efficiency)
    most_consistent_idx = np.argmin([np.std(rewards[name])/np.mean(rewards[name]) if np.mean(rewards[name]) > 0 else float('inf') for name in strategy_names])
    
    winner_text = f"🏆 WINNERS:\n"
    winner_text += f"• Best Reward: {strategy_names[best_reward_idx]} ({avg_rewards[best_reward_idx]:.0f})\n"
    winner_text += f"• Best Efficiency: {strategy_names[best_efficiency_idx]} ({avg_efficiency[best_efficiency_idx]:.3f})\n"
    winner_text += f"• Most Consistent: {strategy_names[most_consistent_idx]}"
    
    fig.text(0.02, 0.02, winner_text, fontsize=11, fontweight='bold',
             bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgreen", alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('strategy_comparison_detailed.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
    print("DQN Road Repair Evaluation")
    print("=" * 50)
    
    strategies = compare_strategies_detailed()
    
    print("\nEvaluation completed! Check the generated plots for detailed analysis.")
