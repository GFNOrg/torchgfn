"""Transition contract that every environment must satisfy (issue #330)."""

from copy import deepcopy

import pytest
import torch

from gfn.gym import (
    BitSequence,
    BitSequencePlus,
    Box,
    BoxPolar,
    ConditionalHyperGrid,
    DiscreteEBM,
    HyperGrid,
    Line,
    NonAutoregressiveBitSequence,
    PerfectBinaryTree,
    SetAddition,
)

BATCH_SIZE = 4


def _discrete(*actions):
    return torch.tensor(actions, dtype=torch.long).unsqueeze(-1)


# Environment factory and one valid action per row from s0. The same actions
# are valid backward actions from the resulting states.
ENVS = {
    "HyperGrid": (
        lambda: HyperGrid(ndim=2, height=8, validate_modes=False),
        _discrete(0, 0, 1, 1),
    ),
    "ConditionalHyperGrid": (
        lambda: ConditionalHyperGrid(ndim=2, height=8, validate_modes=False),
        _discrete(0, 0, 1, 1),
    ),
    "Line": (
        lambda: Line(mus=[0.0], sigmas=[0.1], init_value=0.0),
        torch.full((BATCH_SIZE, 1), 0.1),
    ),
    "Box": (lambda: Box(delta=0.1), torch.full((BATCH_SIZE, 2), 0.05)),
    "BoxPolar": (lambda: BoxPolar(delta=0.1), torch.full((BATCH_SIZE, 2), 0.05)),
    "BitSequence": (
        lambda: BitSequence(word_size=4, seq_size=120),
        _discrete(0, 1, 2, 3),
    ),
    # Actions 0-15 append a word and actions 16-31 prepend one.
    "BitSequencePlus": (
        lambda: BitSequencePlus(word_size=4, seq_size=120),
        _discrete(0, 1, 16, 17),
    ),
    "NonAutoregressiveBitSequence": (
        lambda: NonAutoregressiveBitSequence(word_size=4, seq_size=120),
        _discrete(0, 1, 2, 3),
    ),
    "DiscreteEBM": (lambda: DiscreteEBM(ndim=4), _discrete(0, 1, 4, 5)),
    "SetAddition": (
        lambda: SetAddition(n_items=4, max_items=3, reward_fn=lambda s: s.sum(-1)),
        _discrete(0, 1, 2, 3),
    ),
    "PerfectBinaryTree": (
        lambda: PerfectBinaryTree(depth=3, reward_fn=lambda s: s.float() + 1),
        _discrete(0, 1, 0, 1),
    ),
}


def _assert_unchanged(before, after):
    assert torch.equal(before.tensor, after.tensor)
    if hasattr(before, "length"):
        assert torch.equal(before.length, after.length)


@pytest.mark.parametrize("name", list(ENVS))
def test_transitions_leave_input_states_unchanged(name):
    make_env, actions_tensor = ENVS[name]
    env = make_env()
    actions = env.Actions(actions_tensor)

    s0 = env.reset(batch_shape=(BATCH_SIZE,))
    s0_before = deepcopy(s0)
    s1 = env.step(s0, actions)
    _assert_unchanged(s0_before, s0)

    s1_before = deepcopy(s1)
    s0_again = env.backward_step(s1, actions)
    _assert_unchanged(s1_before, s1)
    assert torch.equal(s0_again.tensor, s0.tensor)


def test_legacy_step_override_warns_and_keeps_the_sampler_guard():
    with pytest.warns(DeprecationWarning, match="_transition"):

        class LegacyHyperGrid(HyperGrid):
            def step(self, states, actions):
                return self._transition(states, actions)

    env = LegacyHyperGrid(ndim=2, height=8, validate_modes=False)
    actions = env.Actions(_discrete(0, env.n_actions - 1))
    next_states = env._step(env.reset(batch_shape=(2,)), actions)
    assert next_states.tensor.tolist() == [[1, 0], env.sf.tolist()]
