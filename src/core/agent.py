from __future__ import annotations

from collections import deque
import datetime
import os
import random
from typing import Any, Optional, Sequence, Tuple

import numpy as np
import tensorflow
import keras

from gymnasium.spaces import utils as gym_utils
from keras import Model
from keras.src.layers import Dense, Input, concatenate, Flatten, BatchNormalization
from keras.src.optimizers import Adam
from keras.losses import Huber
from scipy.optimize import milp, LinearConstraint, Bounds

from src.core.utils import COST_COMPLEXITY_TO_PERCENT


class Agent:
    def __init__(
        self,
        env,
        backup_name: str,
        resource_amount: int = 100,
        num_processes: int = 1,
        load_path: str | None = None,
        mitigations_cache: Optional[Sequence[Any]] = None,
        techniques_cache: Optional[Sequence[Any]] = None,
        epsilon: float = 1.0,
        memory_length: int = 10_000,
        learning_rate: float = 0.0001,
        warm_up_size: int = 500,
        decay_steps: int = 2_000,
        action_selection: str = "greedy",
        log_dir: str = "persistent/logs/fit",
    ):
        self.env = env
        self.weight_backup = f"persistent/{backup_name}"

        self.state_size = self.env.obs_n
        self.action_size = self.env.action_n

        self.memory = deque(maxlen=memory_length)

        self.learning_rate = learning_rate
        self.gamma = 0.95

        self.epsilon_max = float(epsilon)
        self.epsilon = float(epsilon)
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.9995

        self.max_delay = 1

        self.warm_up_size = warm_up_size
        self.decay_steps = decay_steps

        self.mitigations_cache = list(mitigations_cache) if mitigations_cache is not None else []
        self.techniques_cache = list(techniques_cache) if techniques_cache is not None else []

        self.mitigations_count = len(self.mitigations_cache)
        self.techniques_count = len(self.techniques_cache)

        if load_path:
            self.brain = keras.models.load_model(load_path)
        else:
            self.brain = self._build_model()

        self.max_resource = resource_amount
        self.current_free_resources = self.max_resource

        self.log_dir = os.path.join(log_dir, datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
        self.epochs = 0

        self.defense_scaling_anchors = self._create_budget_multipliers()
        self.action_selection = action_selection

    def _build_model(self) -> Model:
        input_miti = Input((1, self.mitigations_count), name="mitigation_maturity")
        input_tech = Input((1, self.techniques_count), name="verified_techniques")

        dense_miti = Flatten()(input_miti)
        dense_tech = Flatten()(input_tech)

        middle = concatenate([dense_miti, dense_tech])

        out = Dense(512, activation="relu")(middle)
        out = BatchNormalization()(out)
        out = Dense(512, activation="relu")(out)
        out = BatchNormalization()(out)
        out = Dense(256, activation="relu")(out)
        out = Dense(self.action_size, activation=None)(out)

        model = Model(inputs=[input_miti, input_tech], outputs=out)
        model.compile(loss=Huber(), optimizer=Adam(learning_rate=self.learning_rate), metrics=["mae"])
        return model

    def save_model(self):
        self.brain.save(self.weight_backup)

    def _flatten_observation(self, obs) -> Tuple[np.ndarray, np.ndarray]:
        state_miti = gym_utils.flatten(self.env.observation_space[0], obs[0]).reshape(
            (1, 1, self.mitigations_count)
        )
        state_verified = gym_utils.flatten(self.env.observation_space[1], obs[1]).reshape(
            (1, 1, self.techniques_count)
        )
        return state_miti, state_verified

    def _reshape_observation(self, state_mit_maturity: np.ndarray, state_tech: np.ndarray):
        return [
            state_mit_maturity.reshape((1, self.mitigations_count)),
            state_tech.reshape((1, self.techniques_count)),
        ]

    def q_values(self, obs) -> np.ndarray:
        state_mit_maturity, state_tech = self._flatten_observation(obs)
        q_batch = self.brain.predict([state_mit_maturity, state_tech], verbose=0)
        return q_batch[0]

    def get_action(self, obs, env):
        state_mit_maturity, state_tech = self._flatten_observation(obs)

        act_values = self.brain.predict([state_mit_maturity, state_tech], verbose=0, batch_size=1)[0]

        summary_writer = tensorflow.summary.create_file_writer(f"{self.log_dir}/train")
        with summary_writer.as_default():
            tensorflow.summary.scalar(
                name="Average Q Value",
                data=float(np.mean(act_values)),
                step=self.epochs,
            )

        if np.random.random() < self.epsilon:
            action, total_cost = self._random_action_selection(env)
        else:
            if self.action_selection == "knapsack":
                action, total_cost = self._knapsack_action_selection(act_values, env)
            else:
                action, total_cost = self._greedy_action_selection(act_values, env)

        self.current_free_resources -= total_cost
        return action

    def replay(self, sample_batch_size: int, decay: bool):
        tensorboard_callback = tensorflow.keras.callbacks.TensorBoard(
            log_dir=self.log_dir, histogram_freq=1
        )
        summary_writer = tensorflow.summary.create_file_writer(f"{self.log_dir}/train")

        if len(self.memory) < self.warm_up_size:
            return

        sample_batch = random.sample(self.memory, sample_batch_size)

        x1, x2, y, r, l = [], [], [], [], []
        for item in sample_batch:
            obs = item["obs"]
            x1.append(obs[0])
            x2.append(obs[1])
            y.append(item["target"])
            r.append(sum(item["reward"].values()))
            l.append(item["length"])

        hist = self.brain.fit(
            [np.asarray(x1), np.asarray(x2)],
            np.asarray(y),
            epochs=1 + self.epochs,
            verbose=0,
            callbacks=[tensorboard_callback],
            initial_epoch=self.epochs,
        )

        if len(r):
            with summary_writer.as_default():
                tensorflow.summary.scalar(name="Average Reward", data=float(np.mean(r)), step=self.epochs)
                tensorflow.summary.scalar(name="Average Episode Length", data=float(np.mean(l)), step=self.epochs)
                tensorflow.summary.scalar(name="Average Reward in Memory", data=float(self._get_memory_reward()), step=self.epochs)
                tensorflow.summary.scalar(name="Length of Memory", data=len(self.memory), step=self.epochs)

        self.epochs += 1
        if self.epsilon > self.epsilon_min and decay:
            self.epsilon = max(
                self.epsilon_min,
                self.epsilon_max - (self.epsilon_max - self.epsilon_min) * (self.epochs / self.decay_steps),
            )

    def combine_memory(self, results):
        for mem in results:
            self.memory.append(mem)

    def preprocess(self, raw):
        x = []
        for sample in raw:
            state_f, action, reward, next_state, done, length, _, = sample
            if not len(reward):
                continue

            state_mit_maturity, state_tech = self._flatten_observation(state_f)

            processed_reward = {}
            for rdict in reward:
                for key, val in rdict.items():
                    processed_reward[key] = processed_reward.get(key, 0) + val

            target_f = self.brain.predict([state_mit_maturity, state_tech], verbose=0)[0]
            target_f = target_f.reshape((self.mitigations_count, 1))

            for key in processed_reward.keys():
                target_f[int(key)] = processed_reward[key]

            x.append(
                {
                    "obs": self._reshape_observation(state_mit_maturity, state_tech),
                    "target": target_f.reshape(1, self.env.action_n),
                    "reward": processed_reward,
                    "length": length,
                    "done": done,
                    "epoch": self.epochs,
                }
            )
        return x

    def get_cost_from_maturity(self, mitigation: Any, maturity: float) -> float:
        base_percentage = COST_COMPLEXITY_TO_PERCENT[mitigation["cost"]][mitigation["complexity"]]
        mult = self._get_budget_multiplier(maturity)
        return (base_percentage * 100.0) * mult

    def _greedy_action_selection(self, q_values: np.ndarray, env) -> Tuple[list, float]:
        action = [0 for _ in range(self.action_size)]
        sorted_q = list(np.argsort(q_values))
        sorted_q.reverse()

        total_cost = 0.0
        for idx in sorted_q:
            mitigation_choice = int(np.unravel_index(idx, self.mitigations_count)[0])
            maturity = float(env.mitigation_maturity[mitigation_choice])
            cost = self.get_cost_from_maturity(self.mitigations_cache[mitigation_choice], maturity)

            if cost + total_cost <= self.max_resource:
                total_cost += cost
                action[mitigation_choice] = 1
            else:
                break

        return action, total_cost

    def _knapsack_action_selection(self, q_values: np.ndarray, env) -> Tuple[list, float]:
        n = len(q_values)

        costs = np.array(
            [
                self.get_cost_from_maturity(self.mitigations_cache[i], float(env.mitigation_maturity[i]))
                for i in range(n)
            ],
            dtype=float,
        )

        c = -q_values
        A_ub = costs.reshape(1, -1)
        b_ub = np.array([self.max_resource], dtype=float)

        bounds = Bounds(lb=np.zeros(n), ub=np.ones(n))
        integrality = np.ones(n)

        constraints = LinearConstraint(A_ub, -np.inf, b_ub)
        result = milp(c=c, constraints=constraints, bounds=bounds, integrality=integrality)

        if result.success:
            action = np.round(result.x).astype(int).tolist()
            total_cost = float(sum(costs[i] for i in range(n) if action[i] == 1))
        else:
            action, total_cost = self._greedy_action_selection(q_values, env)

        return action, total_cost

    def _random_action_selection(self, env) -> Tuple[list, float]:
        action = [0 for _ in range(self.action_size)]
        total_cost = 0.0

        indices = list(range(self.mitigations_count))
        random.shuffle(indices)

        for idx in indices:
            maturity = float(env.mitigation_maturity[idx])
            cost = self.get_cost_from_maturity(self.mitigations_cache[idx], maturity)
            if cost + total_cost <= self.max_resource:
                total_cost += cost
                action[idx] = 1

        return action, total_cost

    def _create_budget_multipliers(self):
        anchors = [
            (0.1, 1.0 / COST_COMPLEXITY_TO_PERCENT["MEDIUM"]["LOW"]),
            (0.2, 1.0 / COST_COMPLEXITY_TO_PERCENT["MEDIUM"]["MEDIUM"]),
            (0.3, 1.0 / COST_COMPLEXITY_TO_PERCENT["MEDIUM"]["HIGH"]),
            (0.4, 1.0 / COST_COMPLEXITY_TO_PERCENT["MEDIUM"]["HIGH"]),
            (0.5, 1.0 / COST_COMPLEXITY_TO_PERCENT["MEDIUM"]["VERY_HIGH"]),
            (0.6, 1.0 / COST_COMPLEXITY_TO_PERCENT["HIGH"]["MEDIUM"]),
            (0.7, 1.0 / COST_COMPLEXITY_TO_PERCENT["HIGH"]["HIGH"]),
            (0.8, 1.0 / COST_COMPLEXITY_TO_PERCENT["HIGH"]["VERY_HIGH"]),
            (0.9, 1.0 / COST_COMPLEXITY_TO_PERCENT["VERY_HIGH"]["HIGH"]),
            (1.00, 1.0 / COST_COMPLEXITY_TO_PERCENT["VERY_HIGH"]["VERY_HIGH"]),
        ]
        return sorted(anchors, key=lambda a: a[0])

    def _get_budget_multiplier(self, maturity: float) -> float:
        if maturity <= self.defense_scaling_anchors[0][0]:
            return float(self.defense_scaling_anchors[0][1])
        if maturity >= self.defense_scaling_anchors[-1][0]:
            return float(self.defense_scaling_anchors[-1][1])

        for (x0, y0), (x1, y1) in zip(self.defense_scaling_anchors, self.defense_scaling_anchors[1:]):
            if maturity <= x1:
                t = (maturity - x0) / (x1 - x0)
                return float(y0 + t * (y1 - y0))

        return float(self.defense_scaling_anchors[-1][1])

    def _get_memory_reward(self) -> float:
        rewards = []
        for item in self.memory:
            rewards.append(sum(item["reward"].values()))
        return float(np.mean(rewards)) if rewards else 0.0
