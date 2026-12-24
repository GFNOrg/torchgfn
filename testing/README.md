Code coverage handles this folder only.

E.g., it does not count `tutorials/examples/test_scripts.py`.

## Golden gate

`golden_gate.py` checks that a change does not change numbers. It runs a fixed set
of seeded cases (environment, loss) on a reference commit and on the local checkout,
and compares the forward and backward trajectories, the losses and the gradients
bit for bit.

```bash
python testing/golden_gate.py --ref origin/master
```

The last line gives the number of cases and the number of differences. The exit
status is 1 if there is a difference. Run it for each refactor. To add a case, add an
environment or a loss to `build_case` in that file.

The gate also runs the example scripts of `tutorials/examples` with the small
budgets of their smoke tests, and compares each loss that a script sends to
`backward`. Each commit runs its own scripts, so the reference commit must have
each script in the list of the gate.

CI runs the gate on each pull request against its base commit. For a pull request
that changes numbers on purpose, add the label `numeric-change` before the push;
CI then skips the gate.
