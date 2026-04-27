import numpy as np

from ..core.types import SimulationStepResult


class BeamStepSimulator:
    def __init__(self, env):
        self.env = env

    def simulate_for_adversary(
        self,
        *,
        state: dict,
        action,
        adversary_idx: int,
        forced_tech_idx: int,
        forced_tech_probability: float = 0.0,
    ) -> SimulationStepResult:
        original_state = self.env.get_state()

        try:
            self.env._restore_state(state)

            adv = self.env.adversaries[adversary_idx]

            adv.next_tech_idx = int(forced_tech_idx)
            adv.next_tech_probability = float(forced_tech_probability)

            attrs = self.env.world.technique_attrs[int(forced_tech_idx)]
            tactic_ids = getattr(attrs, "tactic_ids", None) or []
            adv.next_phase = str(tactic_ids[0]).lower() if tactic_ids else adv.initial_access_id

            technique_id = self.env.world.technique_ids[int(forced_tech_idx)]

            if isinstance(action, np.ndarray):
                action_vec = action.astype(int).tolist()
            else:
                action_vec = list(map(int, action))

            before_history_len = len(getattr(adv, "successful_action_history", []))

            defense_success, mitigation_idxs = adv.step(action_vec)

            self.env.number_steps += 1

            after_history_len = len(getattr(adv, "successful_action_history", []))
            attacker_advanced = after_history_len > before_history_len

            win = bool(getattr(adv, "out_of_resources", False))
            done = win or bool(adv.has_impacted())

            reward_dict = (
                self.env._get_reward(mitigation_idxs, win)
                if mitigation_idxs
                else {}
            )
            reward = float(sum(reward_dict.values())) if reward_dict else 0.0

            return SimulationStepResult(
                state=self.env.get_state(),
                obs=self.env._get_obs(),
                reward=reward,
                done=done,
                win=win,
                adversary_technique_id=technique_id,
                defense_success=bool(defense_success),
                attacker_advanced=bool(attacker_advanced),
                mitigation_idxs=[int(x) for x in mitigation_idxs],
            )

        finally:
            self.env._restore_state(original_state)