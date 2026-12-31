import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from agents.rl_agent import RLAgent
from agents.rl_env import (
    ALL_ACTIONS,
    ACTION_TO_ID,
    Game1978Env,
    ID_TO_ACTION,
    NUM_ACTIONS,
)
from engine.game import Game1978
from engine.rules_config import RulesConfig


def test_action_encoding_bijection():
    assert NUM_ACTIONS == 55
    assert len(ACTION_TO_ID) == NUM_ACTIONS
    for idx, action in enumerate(ALL_ACTIONS):
        assert ACTION_TO_ID[action] == idx
        assert ID_TO_ACTION[idx] == action


def test_gym_env_masks_and_rollout():
    env = Game1978Env(config=RulesConfig(num_players=4), seed=7)
    obs, _ = env.reset(seed=7)

    assert obs.shape == env.observation_space.shape
    assert np.all(obs >= 0.0) and np.all(obs <= 1.0)

    done = False
    steps = 0
    while not done and steps < 200:
        mask = env.action_masks()
        assert mask.shape == (NUM_ACTIONS,)
        assert mask.any()

        # Verify exact match with engine legal moves
        assert env.state is not None
        expected_legal = set(env.engine.get_legal_actions(env.state, env.agent_seat))
        masked_legal = {ID_TO_ACTION[i] for i in np.where(mask)[0]}
        assert masked_legal == expected_legal

        action_id = int(np.where(mask)[0][0])
        obs, reward, terminated, truncated, _ = env.step(action_id)
        done = terminated or truncated
        steps += 1

    assert done


def test_maskable_ppo_smoke_and_legality():
    base_env = Game1978Env(config=RulesConfig(num_players=4), seed=11)
    env = ActionMasker(base_env, lambda e: e.action_masks())

    model = MaskablePPO(
        "MlpPolicy",
        env,
        n_steps=64,
        batch_size=32,
        n_epochs=2,
        policy_kwargs={"net_arch": [32, 32]},
        seed=11,
        verbose=0,
    )
    model.learn(total_timesteps=128)

    rl_agent = RLAgent(model=model, deterministic=True)
    engine = Game1978(RulesConfig(num_players=4), seed=12)
    state = engine.new_game()
    while not state.is_over:
        p = state.current_player
        legal = engine.get_legal_actions(state, p)
        action = rl_agent(state, p, legal)
        assert action in legal
        engine.step(state, action)