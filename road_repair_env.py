
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from typing import Optional
from deterioration_model import MarkovDeteriorationModel, damage_to_state

class RoadRepairEnv(gym.Env):
    def __init__(self, road_df, max_steps=50, budget=100000, markov_model: Optional[MarkovDeteriorationModel] = None,
                 season_period: int = 12,
                 reward_alpha: float = 1.0,
                 reward_beta: float = 1.0,
                 reward_gamma: float = 0.1,
                 critical_damage_threshold: float = 0.6):
        super(RoadRepairEnv, self).__init__()

        self.original_df = road_df.copy()
        self.df = road_df.copy()
        self.max_steps = max_steps
        self.budget = budget
        self.remaining_budget = budget
        self.current_step = 0
        self.repaired = set()
        self.repair_log = []

        self.num_roads = len(self.df)

        # Markov deterioration model setup (7 damage states across [0,1])
        self.num_damage_states = 7
        self.state_bins = np.linspace(0.0, 1.0 + 1e-6, self.num_damage_states + 1).tolist()
        if markov_model is None:
            # Default: mostly stay, some chance to worsen by one state
            tm = np.eye(self.num_damage_states) * 0.85
            for i in range(self.num_damage_states):
                if i < self.num_damage_states - 1:
                    tm[i, i + 1] += 0.15
                else:
                    tm[i, i] += 0.15
            tm = tm / tm.sum(axis=1, keepdims=True)
            self.markov_model = MarkovDeteriorationModel(num_states=self.num_damage_states, transition_matrix=tm)
        else:
            self.markov_model = markov_model
        # Discrete damage states per segment (aligned with df index)
        self.segment_state = None

        # Seasonality and reward shaping parameters
        self.season_period = max(1, int(season_period))
        self.reward_alpha = float(reward_alpha)
        self.reward_beta = float(reward_beta)
        self.reward_gamma = float(reward_gamma)
        self.critical_damage_threshold = float(critical_damage_threshold)

        # Precompute segment categories for conditional transitions
        # Traffic bins (low, mid, high) by quantiles for stability
        if 'traffic' in self.df.columns:
            q33 = self.df['traffic'].quantile(0.33)
            q66 = self.df['traffic'].quantile(0.66)
            def traffic_bucket(v):
                if v <= q33:
                    return 'low'
                elif v <= q66:
                    return 'mid'
                else:
                    return 'high'
            self.df['traffic_bucket'] = self.df['traffic'].apply(traffic_bucket)
        else:
            self.df['traffic_bucket'] = 'mid'

        # Normalize highway type to a coarse class
        def coarse_highway(v):
            t = v
            if isinstance(t, list) and t:
                t = t[0]
            t = str(t).lower()
            if 'motorway' in t:
                return 'motorway'
            if 'trunk' in t or 'primary' in t:
                return 'primary'
            if 'secondary' in t:
                return 'secondary'
            return 'local'
        self.df['highway_coarse'] = self.df.get('highway', 'local').apply(coarse_highway)

        # Build baseline conditional transition matrices per (highway_coarse, traffic_bucket)
        self._conditional_tms = {}
        for hwy in ['motorway', 'primary', 'secondary', 'local']:
            for tb in ['low', 'mid', 'high']:
                base = np.eye(self.num_damage_states) * 0.85
                # Heavier traffic/higher class -> slightly faster deterioration
                worsen_bonus = 0.10
                if tb == 'high':
                    worsen_bonus += 0.05
                if hwy in ['motorway', 'primary']:
                    worsen_bonus += 0.03
                for i in range(self.num_damage_states):
                    if i < self.num_damage_states - 1:
                        base[i, i + 1] += worsen_bonus
                    else:
                        base[i, i] += worsen_bonus
                base = base / base.sum(axis=1, keepdims=True)
                self._conditional_tms[(hwy, tb)] = base

        # Critical corridors for penalty term
        self._critical_corridors = set([
            "Mettupalayam Road", "Avinashi Road", "Trichy Road", "Sathy Road", "DB Road"
        ])

        self.action_space = spaces.Discrete(self.num_roads)
        self.observation_space = spaces.Box(
            low=0,
            high=np.inf,
            shape=(self.num_roads, 3),
            dtype=np.float32
        )

    def reset(self):
        self.df = self.original_df.copy()
        self.remaining_budget = self.budget
        self.current_step = 0
        self.repaired = set()
        self.repair_log = []
        # Initialize discrete states from current damage
        states, _, _ = damage_to_state(self.df['damage_level'].values, num_states=self.num_damage_states)
        # Store as pandas Series indexed by df index for stable alignment
        self.segment_state = pd.Series(states, index=self.df.index)
        return self._get_observation()

    def step(self, action):
        done = False
        reward = 0

        if self.remaining_budget <= 0 or self.current_step >= self.max_steps:
            done = True
            return self._get_observation(), reward, done, {}

        row = self.df.loc[action]  # ✅ index-based access

        if action in self.repaired:
            reward = -1  # Penalty for repeating
        elif self.remaining_budget >= row['repair_cost']:
            # ✅ Log before repair
            self.repair_log.append({
                'index': action,
                'name': row['name'],
                'damage_level': row['damage_level'],
                'traffic': row['traffic'],
                'repair_cost': row['repair_cost'],
                'priority_score': row['priority_score']
            })

            # ✅ Perform repair
            self.df.at[action, 'damage_level'] = 0.0
            if self.segment_state is not None and action in self.segment_state.index:
                self.segment_state.at[action] = 0  # reset to best state
            self.remaining_budget -= row['repair_cost']
            base_reward = row['priority_score']
            # Reward shaping: expected damage reduction term
            expected_reduction = self._expected_damage_reduction_for_action(action)
            shaped_reward = (self.reward_alpha * base_reward) + (self.reward_beta * expected_reduction)
            # Scale reward to reasonable range (reduce from 10.0 to 1.0)
            reward = shaped_reward * 1.0
            self.repaired.add(action)
        else:
            reward = -5  # Penalty for insufficient budget

        # Apply deterioration to all unrepaired segments after action
        self._apply_markov_deterioration()

        # Recompute dependent metrics after deterioration
        self._recompute_metrics()

        # Penalty for unrepaired critical corridors above threshold (reduced)
        critical_penalty = self._critical_corridor_penalty()
        # Only apply penalty if there are actually critical roads in bad condition
        if critical_penalty > 0:
            reward -= self.reward_gamma * critical_penalty * 0.01  # Reduce penalty by 100x

        self.current_step += 1
        done = self.current_step >= self.max_steps or self.remaining_budget <= 0

        info = {
            'base_reward': float(base_reward) if 'base_reward' in locals() else 0.0,
            'expected_reduction': float(expected_reduction) if 'expected_reduction' in locals() else 0.0,
            'critical_penalty': float(critical_penalty),
            'shaped_reward': float(reward)
        }
        return self._get_observation(), reward, done, info

    def _get_observation(self):
        return self.df[['traffic', 'damage_level', 'repair_cost']].values.astype(np.float32)

    def render(self):
        print(f"\nStep {self.current_step}/{self.max_steps}")
        print(f"Remaining Budget: ₹{self.remaining_budget:.2f}")
        print(f"Segments repaired so far: {len(self.repaired)}")

        if self.repair_log:
            print("\n  Repaired Segments:")
            for entry in self.repair_log:
                print(f"  - Segment {entry['index']} | Name: {entry['name']} | "
                      f"Damage: {entry['damage_level']:.2f} | Traffic: {entry['traffic']} | "
                      f"Cost: ₹{entry['repair_cost']:.2f} | Priority: {entry['priority_score']:.2f}")

    # -----------------------
    # Internal helpers
    # -----------------------
    def _apply_markov_deterioration(self):
        if self.segment_state is None:
            return
        # Deteriorate only segments not repaired yet
        for idx in self.df.index:
            if idx in self.repaired:
                continue
            current_state = int(self.segment_state.at[idx])
            # Select conditional matrix and apply seasonal adjustment
            tm = self._transition_matrix_for_segment(idx)
            probs = tm[current_state]
            # Sample next state
            next_state = int(np.random.choice(self.num_damage_states, p=probs))
            self.segment_state.at[idx] = next_state
            # Map state to damage as bin midpoint
            low = self.state_bins[next_state]
            high = self.state_bins[next_state + 1]
            self.df.at[idx, 'damage_level'] = float((low + high) / 2.0)

    def _transition_matrix_for_segment(self, idx):
        hwy = self.df.at[idx, 'highway_coarse'] if 'highway_coarse' in self.df.columns else 'local'
        tb = self.df.at[idx, 'traffic_bucket'] if 'traffic_bucket' in self.df.columns else 'mid'
        base = self._conditional_tms.get((hwy, tb), self.markov_model.transition_matrix)
        # Seasonal adjustment: increase worsen probability during wet season (simple 4-step window)
        if self.season_period > 0:
            phase = self.current_step % self.season_period
            wet = (phase >= int(0.5 * self.season_period)) and (phase < int(0.75 * self.season_period))
            if wet:
                mat = base.copy()
                for i in range(self.num_damage_states):
                    if i < self.num_damage_states - 1:
                        mat[i, i + 1] *= 1.2
                mat = mat / mat.sum(axis=1, keepdims=True)
                return mat
        return base

    def _expected_damage_reduction_for_action(self, idx):
        """Counterfactual: expected damage next step without repair vs with repair (state reset)."""
        if self.segment_state is None:
            return 0.0
        current_state = int(self.segment_state.at[idx])
        tm = self._transition_matrix_for_segment(idx)
        
        # Expected damage without repair (current state deteriorates)
        probs_no = tm[current_state]
        exp_damage_no = 0.0
        for s_next, p in enumerate(probs_no):
            low = self.state_bins[s_next]
            high = self.state_bins[s_next + 1]
            exp_damage_no += p * float((low + high) / 2.0)
        
        # Expected damage with repair (reset to state 0, then deteriorates)
        probs_with = tm[0]
        exp_damage_with = 0.0
        for s_next, p in enumerate(probs_with):
            low = self.state_bins[s_next]
            high = self.state_bins[s_next + 1]
            exp_damage_with += p * float((low + high) / 2.0)
        
        # Calculate reduction and scale it up for more meaningful rewards
        reduction = max(0.0, exp_damage_no - exp_damage_with)
        
        # Scale up the reduction to make it more significant
        # Multiply by traffic factor to make it more meaningful
        traffic_factor = self.df.at[idx, 'traffic'] / 100.0  # Scale traffic
        scaled_reduction = reduction * traffic_factor * 10.0  # Scale up by 10x
        
        return scaled_reduction

    def _critical_corridor_penalty(self):
        """Aggregate penalty mass for critical corridors above a damage threshold."""
        if 'name' not in self.df.columns:
            return 0.0
        
        # More flexible matching - check if any critical keyword appears in road name
        mask = self.df['name'].apply(lambda n: isinstance(n, str) and any(c.lower() in str(n).lower() for c in self._critical_corridors))
        
        # Set damage threshold to only include severely damaged roads
        high_damage = self.df['damage_level'] >= 0.7  # Only severely damaged roads
        not_repaired = ~self.df.index.isin(self.repaired)
        count = int((mask & high_damage & not_repaired).sum())
        
        # Debug: print when penalty is applied (disabled during training)
        # if count > 0:
        #     print(f"Critical penalty applied: {count} roads with damage >= 0.7")
        
        return float(count)

    def _recompute_metrics(self):
        # Recompute PCI
        self.df['PCI'] = (1.0 - self.df['damage_level'].clip(0.0, 1.0)) * 100.0
        # Recompute priority score (traffic * damage * social_weight) with reasonable scaling
        if 'social_weight' in self.df.columns:
            # More conservative normalization to keep scores reasonable
            traffic_norm = self.df['traffic'] / 100.0  # Scale traffic to 0-100 range
            social_norm = self.df['social_weight'] / 10.0  # Scale social weight
            self.df['priority_score'] = traffic_norm * self.df['damage_level'] * social_norm
        else:
            # More conservative normalization for traffic
            traffic_norm = self.df['traffic'] / 100.0
            self.df['priority_score'] = traffic_norm * self.df['damage_level']
        
        # Cap priority score at reasonable maximum (100)
        self.df['priority_score'] = self.df['priority_score'].clip(0, 100)
        # Recompute repair cost consistent with preprocess formula
        base_rate = 5
        traffic_factor = self.df['traffic'] / self.df['traffic'].max()
        damage_factor = self.df['damage_level']
        if 'length' in self.df.columns:
            length = self.df['length'].fillna(0)
        else:
            # Fallback: unit length if not available
            length = 1.0
        self.df['repair_cost'] = base_rate * length * (1.0 + damage_factor + traffic_factor)
