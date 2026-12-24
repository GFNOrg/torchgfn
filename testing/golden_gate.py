"""Golden gate: checks that this checkout gives the same numbers as a reference commit.

Usage::

    python testing/golden_gate.py --ref <git ref>

Each case builds an environment and a GFlowNet from a fixed seed, samples forward
trajectories, computes the loss and its gradients, and samples backward trajectories
from the terminating states. An example case runs one script of
``tutorials/examples`` with a small budget and records each loss that the script
sends to ``backward``. The cases run two times, in
two processes: one process imports ``gfn`` from the ``src/`` of the reference commit,
the other imports it from the local ``src/``. All recorded tensors must be equal bit
for bit. The exit status is 1 if one tensor is different.

A refactor must pass this gate. A change that is intended to give different numbers
must say so, and moves the reference.
"""

import argparse
import os
import subprocess
import sys
import tempfile
from argparse import Namespace
from dataclasses import asdict
from pathlib import Path
from typing import Callable
from unittest import mock

import torch

import gfn
from gfn.env import Env
from gfn.estimators import DiscretePolicyEstimator, ScalarEstimator
from gfn.gflownet import (
    DBGFlowNet,
    FMGFlowNet,
    GFlowNet,
    LogPartitionVarianceGFlowNet,
    ModifiedDBGFlowNet,
    SubTBGFlowNet,
    TBGFlowNet,
)
from gfn.gym import (
    BitSequence,
    Box,
    DiscreteEBM,
    HyperGrid,
    NonAutoregressiveBitSequence,
    PerfectBinaryTree,
    SetAddition,
)
from gfn.gym.helpers.box_utils import (
    BoxCartesianPBEstimator,
    BoxCartesianPBMLP,
    BoxCartesianPFEstimator,
    BoxCartesianPFMLP,
)
from gfn.preprocessors import IdentityPreprocessor, KHotPreprocessor
from gfn.samplers import Sampler
from gfn.utils.common import set_seed
from gfn.utils.modules import MLP

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED = 0
N_TRAJECTORIES = 16
BOX_N_COMPONENTS = 3

ENVS: dict[str, Callable[[], Env]] = {
    "HyperGrid": lambda: HyperGrid(ndim=2, height=4, validate_modes=False),
    "DiscreteEBM": lambda: DiscreteEBM(ndim=4),
    "Box": lambda: Box(delta=0.25),
    "BitSequence": lambda: BitSequence(word_size=2, seq_size=8, n_modes=2),
    "NonAutoregressiveBitSequence": lambda: NonAutoregressiveBitSequence(
        word_size=2, seq_size=8, n_modes=2
    ),
    "SetAddition": lambda: SetAddition(
        n_items=4, max_items=3, reward_fn=lambda x: x.sum(-1).float() + 1.0
    ),
    "PerfectBinaryTree": lambda: PerfectBinaryTree(
        reward_fn=lambda x: x.sum(-1).float() + 1.0, depth=3
    ),
}
LOSS_NAMES = ["TB", "ZVar", "DB", "ModifiedDB", "SubTB", "FM"]


def _is_supported(env_name: str, loss_name: str) -> bool:
    """Flow matching needs discrete actions. Modified detailed balance needs an
    environment where each state can terminate."""
    if loss_name == "FM":
        return env_name != "Box"
    if loss_name == "ModifiedDB":
        return env_name == "HyperGrid"
    return True


CASES = [
    (env_name, loss_name)
    for env_name in ENVS
    for loss_name in LOSS_NAMES
    if _is_supported(env_name, loss_name)
]


def build_case(env_name: str, loss_name: str) -> tuple[Env, GFlowNet]:
    """Builds the environment and the GFlowNet of one case.

    Args:
        env_name: A key of ``ENVS``.
        loss_name: One of ``LOSS_NAMES``.

    Returns:
        The environment and the GFlowNet.
    """
    env = ENVS[env_name]()
    if isinstance(env, HyperGrid):
        preprocessor = KHotPreprocessor(env.height, env.ndim)
    else:
        preprocessor = IdentityPreprocessor(output_dim=env.state_shape[-1])
    input_dim = preprocessor.output_dim
    assert isinstance(input_dim, int)

    if loss_name == "FM":
        module = MLP(input_dim=input_dim, output_dim=env.n_actions)
        log_f_edge = DiscretePolicyEstimator(module, env.n_actions, preprocessor)
        return env, FMGFlowNet(log_f_edge)

    if isinstance(env, Box):
        pf_module = BoxCartesianPFMLP(
            hidden_dim=32, n_hidden_layers=2, n_components=BOX_N_COMPONENTS
        )
        pb_module = BoxCartesianPBMLP(
            hidden_dim=32, n_hidden_layers=2, n_components=BOX_N_COMPONENTS
        )
        pf = BoxCartesianPFEstimator(env, pf_module, n_components=BOX_N_COMPONENTS)
        pb = BoxCartesianPBEstimator(env, pb_module, n_components=BOX_N_COMPONENTS)
    else:
        pf_module = MLP(input_dim=input_dim, output_dim=env.n_actions)
        pb_module = MLP(input_dim=input_dim, output_dim=env.n_actions - 1)
        pf = DiscretePolicyEstimator(pf_module, env.n_actions, preprocessor)
        pb = DiscretePolicyEstimator(
            pb_module, env.n_actions, preprocessor, is_backward=True
        )
    log_f = ScalarEstimator(MLP(input_dim=input_dim, output_dim=1), preprocessor)

    if loss_name == "TB":
        return env, TBGFlowNet(pf=pf, pb=pb)
    if loss_name == "ZVar":
        return env, LogPartitionVarianceGFlowNet(pf=pf, pb=pb)
    if loss_name == "DB":
        return env, DBGFlowNet(pf=pf, pb=pb, logF=log_f)
    if loss_name == "ModifiedDB":
        return env, ModifiedDBGFlowNet(pf=pf, pb=pb)
    return env, SubTBGFlowNet(pf=pf, pb=pb, logF=log_f)


def _as_tensor(value) -> torch.Tensor:
    """Returns the tensor of a states or actions batch, in v2 and in v3 form."""
    return getattr(value, "tensor", value)


def run_case(env_name: str, loss_name: str) -> dict[str, torch.Tensor]:
    """Runs one case from a fixed seed.

    Args:
        env_name: A key of ``ENVS``.
        loss_name: One of ``LOSS_NAMES``.

    Returns:
        The forward trajectories, the loss, the gradients, and the backward
        trajectories that start at the terminating states, by name.
    """
    set_seed(SEED)
    env, gflownet = build_case(env_name, loss_name)
    trajectories = gflownet.sample_trajectories(
        env, n=N_TRAJECTORIES, save_logprobs=True
    )
    loss = gflownet.loss(
        env,
        gflownet.to_training_samples(trajectories),
        recalculate_all_logprobs=False,
    )
    loss.backward()

    record = {
        "states": _as_tensor(trajectories.states),
        "actions": _as_tensor(trajectories.actions),
        "terminating_idx": trajectories.terminating_idx,
        "loss": loss,
        "gradients": torch.cat(
            [p.grad.flatten() for p in gflownet.parameters() if p.grad is not None]
        ),
    }
    if trajectories.log_probs is not None:
        record["log_probs"] = trajectories.log_probs
    pb = getattr(gflownet, "pb", None)
    if pb is not None:
        backward = Sampler(pb).sample_trajectories(
            env, states=trajectories.terminating_states
        )
        record["backward_states"] = _as_tensor(backward.states)
        record["backward_actions"] = _as_tensor(backward.actions)
    return {name: tensor.detach().clone() for name, tensor in record.items()}


def example_cases() -> dict[str, Callable[[], object]]:
    """Returns the example scripts as calls with no arguments, by name.

    Most calls are the smoke tests of ``tutorials/examples/test_scripts.py``, which
    hold the small budgets. The smoke test of the Line example has a batch size
    larger than its budget and thus trains for zero iterations, so that example is
    called here with a batch size of 2.

    The scripts come from the commit under test: ``PYTHONPATH`` holds its root.
    """
    import tutorials.examples.test_scripts as ts

    return {
        "hypergrid_simple": ts.test_hypergrid_simple_smoke,
        "hypergrid_buffer": ts.test_hypergrid_buffer_smoke,
        "hypergrid_gafn": ts.test_hypergrid_gafn_smoke,
        "hypergrid_local_search": ts.test_hypergrid_simple_ls_smoke,
        "hypergrid_ppo": lambda: ts.test_hypergrid_ppo_smoke({}),
        "hypergrid_ppo_sub_eb_tlm": lambda: ts.test_hypergrid_ppo_smoke(
            {"critic": "sub_eb", "learn_pb": "tlm"}
        ),
        "ising": ts.test_ising_smoke,
        "line": lambda: ts.train_line_main(
            Namespace(**asdict(ts.LineArgs(batch_size=2)))
        ),
        "diffusion_sampler": ts.test_diffusion_sampler_smoke,
        "conditional": ts.test_conditional_all_gflownets,
        "graph_ring": ts.test_graph_ring_smoke,
        "graph_triangle": ts.test_graph_triangle_smoke,
        "bayesian_structure": ts.test_bayesian_structure_smoke,
    }


def run_example(example: Callable[[], object]) -> dict[str, torch.Tensor]:
    """Runs one example script from a fixed seed.

    Args:
        example: A value of ``example_cases()``.

    Returns:
        Each loss that the script sent to ``backward``, in order, and the next
        numbers of the random stream after the run.
    """
    losses = []
    backward = torch.Tensor.backward

    def record_then_backward(self, *args, **kwargs):
        losses.append(self.detach().flatten().double())
        return backward(self, *args, **kwargs)

    set_seed(SEED)
    with mock.patch.object(torch.Tensor, "backward", record_then_backward):
        example()
    return {"losses": torch.cat(losses), "next_random": torch.rand(4)}


def record_all(out_path: Path) -> None:
    """Runs all cases and saves the records to ``out_path``."""
    torch.set_num_threads(1)
    records = {f"{env}/{loss}": run_case(env, loss) for env, loss in CASES}
    for name, example in example_cases().items():
        records[f"example/{name}"] = run_example(example)
    torch.save(records, out_path)


def compare(
    reference: dict[str, dict[str, torch.Tensor]],
    candidate: dict[str, dict[str, torch.Tensor]],
) -> list[str]:
    """Finds the tensors that are not equal bit for bit.

    Args:
        reference: The records of the reference commit, by case and by name.
        candidate: The records of the local checkout, in the same form.

    Returns:
        One line of text for each difference. The list is empty if all are equal.
    """
    differences = []
    for case in sorted(reference.keys() | candidate.keys()):
        ref_case, cand_case = reference.get(case, {}), candidate.get(case, {})
        for name in sorted(ref_case.keys() | cand_case.keys()):
            a, b = ref_case.get(name), cand_case.get(name)
            if a is None or b is None:
                differences.append(f"{case} {name}: only in one of the two records")
            elif a.shape != b.shape or a.dtype != b.dtype:
                differences.append(
                    f"{case} {name}: {a.dtype}{tuple(a.shape)} "
                    f"-> {b.dtype}{tuple(b.shape)}"
                )
            elif not ((a == b) | (a.isnan() & b.isnan())).all():
                max_diff = (a.double() - b.double()).abs().nan_to_num(nan=0.0).max()
                differences.append(f"{case} {name}: max abs difference {max_diff:.3e}")
    return differences


def _record_with_root(root: Path, out_path: Path) -> None:
    """Runs ``record_all`` in a new process on the commit in ``root``.

    The process imports ``gfn`` from ``root/src`` and the example scripts from
    ``root/tutorials``. Its output is shown only if it fails.
    """
    result = subprocess.run(
        [sys.executable, __file__, "--record", str(out_path)],
        env={**os.environ, "PYTHONPATH": f"{root / 'src'}{os.pathsep}{root}"},
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        sys.exit(result.stdout[-2000:] + result.stderr[-4000:])


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Checks that this checkout gives the same numbers as a commit."
    )
    parser.add_argument("--ref", help="Git ref of the reference commit.")
    parser.add_argument("--record", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.record is not None:
        expected_src = Path(os.environ["PYTHONPATH"].split(os.pathsep)[0]).resolve()
        actual_src = Path(gfn.__file__).resolve()
        assert expected_src in actual_src.parents, f"gfn came from {actual_src}"
        record_all(args.record)
        return 0

    if args.ref is None:
        parser.error("--ref is required")

    with tempfile.TemporaryDirectory() as tmp:
        archive = subprocess.run(
            ["git", "archive", args.ref, "src", "tutorials"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
        ).stdout
        subprocess.run(["tar", "-x", "-C", tmp], input=archive, check=True)

        _record_with_root(Path(tmp), Path(tmp) / "reference.pt")
        _record_with_root(REPO_ROOT, Path(tmp) / "candidate.pt")
        reference = torch.load(Path(tmp) / "reference.pt")
        candidate = torch.load(Path(tmp) / "candidate.pt")

    differences = compare(reference, candidate)
    for line in differences:
        print(line)
    print(f"{len(reference)} cases against {args.ref}: {len(differences)} differences")
    return 1 if differences else 0


if __name__ == "__main__":
    sys.exit(main())
