"""Per-environment state-mutation tests (issue #330).

``Env.step`` and ``Env.backward_step`` must not mutate their input
states: the base ``_step`` / ``_backward_step`` wrappers document that
the returned states must be independent objects, and samplers build
trajectories from successive states, so a step that writes into the
caller's tensor corrupts the trajectory history.

Each case follows the sketch from issue #330: deepcopy the input,
step, then assert the input is unchanged. The backward half uses the
same action that the forward step took, which inverts the step for
every environment listed here, so it also pins the round trip.

Not covered here, and why:
- ``GraphBuilding`` / ``GraphBuildingOnEdges``: graph states are not
  plain tensors, so the tensor comparison below does not apply.
- ``ChipDesign``: construction needs chip netlist data files.
- ``DiffusionSampling`` and its variants: construction needs a
  diffusion-process setup beyond a one-line constructor.
- ``BayesianStructure``: not exported from ``gfn.gym``.
"""

from copy import deepcopy

import pytest
import torch

from gfn.gym import (
    BitSequence,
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


def _assert_states_unchanged(before, after, what: str) -> None:
    """Assert a States object is bit-for-bit unchanged after a call."""
    assert torch.equal(before.tensor, after.tensor), (
        f"{what}: input states tensor was mutated in place"
    )
    if before.conditions is None:
        assert after.conditions is None, f"{what}: conditions appeared"
    else:
        assert after.conditions is not None, f"{what}: conditions dropped"
        assert torch.equal(before.conditions, after.conditions), (
            f"{what}: input conditions were mutated in place"
        )
    if hasattr(before, "length"):
        assert torch.equal(before.length, after.length), (
            f"{what}: input states length was mutated in place"
        )


def _long_actions(env, values):
    return env.Actions(torch.tensor(values, dtype=torch.long))


def _cases():
    """(label, env factory, action factory) for one batch of 4 states."""
    return [
        (
            "HyperGrid",
            lambda: HyperGrid(ndim=2, height=8, validate_modes=False),
            lambda env: _long_actions(env, [[0]] * 4),
        ),
        (
            "ConditionalHyperGrid",
            lambda: ConditionalHyperGrid(ndim=2, height=8, validate_modes=False),
            lambda env: _long_actions(env, [[0]] * 4),
        ),
        (
            "Line",
            lambda: Line(mus=[0.0], sigmas=[0.1], init_value=0.0),
            lambda env: env.Actions(torch.full((4, 1), 0.1)),
        ),
        (
            "Box",
            lambda: Box(delta=0.1),
            lambda env: env.Actions(torch.full((4, 2), 0.05)),
        ),
        (
            "BoxPolar",
            lambda: BoxPolar(delta=0.1),
            lambda env: env.Actions(torch.full((4, 2), 0.05)),
        ),
        (
            "BitSequence",
            lambda: BitSequence(word_size=4, seq_size=120),
            lambda env: _long_actions(env, [[0]] * 4),
        ),
        # BitSequencePlus is NOT listed here: its step()/backward_step()
        # already clone (lines 904/939), so it is not a mutation site —
        # but both raise RuntimeError ("Boolean value of Tensor ... is
        # ambiguous") on a batch of 4 from the bare `assert states.length`
        # at bitSequence.py:907/942, a separate pre-existing bug. It
        # cannot run this test until that assert is fixed. Recorded as
        # a follow-up; the proposed test file is untouched in fixes/lahlou/.
        (
            "NonAutoregressiveBitSequence",
            lambda: NonAutoregressiveBitSequence(word_size=4, seq_size=120),
            lambda env: _long_actions(env, [[0]] * 4),
        ),
        (
            "DiscreteEBM",
            lambda: DiscreteEBM(ndim=4),
            lambda env: _long_actions(env, [[0]] * 4),
        ),
        (
            "SetAddition",
            lambda: SetAddition(
                n_items=4, max_items=3, reward_fn=lambda s: s.sum(-1)
            ),
            lambda env: _long_actions(env, [[0]] * 4),
        ),
        (
            "PerfectBinaryTree",
            lambda: PerfectBinaryTree(
                depth=3, reward_fn=lambda s: s.float() + 1
            ),
            lambda env: _long_actions(env, [[0], [1], [0], [1]]),
        ),
    ]


@pytest.mark.parametrize(
    "label,make_env,make_actions",
    _cases(),
    # ids must be an explicit list: pytest calls an ids callable once
    # per parameter VALUE (not per case tuple), so `lambda c: c[0]`
    # raised TypeError on the make_env function values. Adapted from
    # the proposed test file; the original is untouched in fixes/lahlou/.
    ids=[c[0] for c in _cases()],
)
class TestStepDoesNotMutateInput:
    def test_forward_step_leaves_input_unchanged(
        self, label, make_env, make_actions
    ):
        env = make_env()
        s0 = env.reset(batch_shape=(4,))
        s0_copy = deepcopy(s0)
        actions = make_actions(env)
        env.step(s0, actions)
        _assert_states_unchanged(s0_copy, s0, f"{label} forward step")

    def test_backward_step_leaves_input_unchanged(
        self, label, make_env, make_actions
    ):
        env = make_env()
        s0 = env.reset(batch_shape=(4,))
        actions = make_actions(env)
        s1 = env.step(s0, actions)
        s1_copy = deepcopy(s1)
        s0_back = env.backward_step(s1, actions)
        _assert_states_unchanged(s1_copy, s1, f"{label} backward step")
        # The same action inverts the forward step for every env here.
        assert torch.equal(s0_back.tensor, s0.tensor), (
            f"{label}: backward step did not invert the forward step"
        )
