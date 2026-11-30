# BSK-RL repository guidelines

BSK-RL is a Python library for spacecraft tasking environments built on Basilisk and
Gymnasium. Use [CONTRIBUTING.md](CONTRIBUTING.md) for the contribution process and [the
PR workflow](.github/workflows/commit_checks.yml) for CI commands.

## Commands

Run commands from the repository root in an active virtual environment. For a new
environment, install the package in editable mode with `python -m pip install -e .` and
install Black and isort with `python -m pip install black isort`. See the [installation
guide](docs/source/install.rst) for Basilisk setup. Run `bskLargeData` if the Basilisk
data required by your tests are missing.

The paths below illustrate the workflow for a change to `src/bsk_rl/gym.py`. Adapt
them to the Python files you changed and run all unit and integration test modules
that cover the affected behavior.

```sh
python -m ruff check .
python -m isort --check-only .
python -m black --check src/bsk_rl/gym.py tests/unittest/test_gym_env.py
python -m pytest -q --durations=5 \
  tests/unittest/test_gym_env.py tests/integration/test_int_gym_env.py
python -m pytest --cov=src/bsk_rl --cov-report=term-missing \
  tests/unittest/test_gym_env.py tests/integration/test_int_gym_env.py
python -m pytest -q tests
```

PR CI runs Ruff and isort. Use Black locally for the formatting check described in
`CONTRIBUTING.md`. Run focused tests first and inspect the coverage report for missed
lines in the changed modules.

GitHub Actions builds the docs for pull requests and publishes them from `develop`.
To preview rendering or reproduce a docs CI failure locally, run `(cd docs && make html)`
with the docs dependencies, Pandoc, and any extras required by the affected notebooks.

## Code structure and style

- Put behavior in its owning module under `src/bsk_rl/`. Actions and observations belong
  in `act/` and `obs/`, scenarios and target construction in `scene/`, rewards and data
  stores in `data/`, communication in `comm/`, satellite composition in `sats/`, and
  Basilisk dynamics and flight software wiring in `sim/`. Use existing base classes and
  helpers when they fit. Keep generic simulator and environment code free of
  feature-specific setup that a component can own.
- Use each component's reset hooks for episode state. Clear prior-episode state in
  `reset_overwrite_previous()` and initialize data when its dependencies are ready.
  Build priors that depend on randomized targets after the scenario initializes the new
  episode. Use the environment's realized epoch where appropriate. See
  [`GeneralSatelliteTasking.reset`](src/bsk_rl/gym.py) for hook order.
- Preserve existing public defaults and action and observation contracts unless the
  issue calls for a behavior change. Make new modes opt-in when they would otherwise
  change existing behavior. Use the supported Basilisk APIs. For events, use
  `conditionFunction` and `actionFunction`, and handle cleanup through the existing
  action and simulator lifecycle.
- Use Black's 88-column Python style, repository Ruff settings, and isort's Black
  profile. Format changed files, keep unrelated lines out of the diff, and justify any
  lint suppression at the affected line. Use precise names and annotations. Document
  fixed units, frames, and time conventions in the API, and add configurable fields only
  when they carry information callers need.
- For a change likely to affect runtime, compare before and after using the same
  scenario, seed, and workload.

## Tests

- Put tests for deterministic logic and edge cases under `tests/unittest/` in the
  subdirectory for the corresponding component. Use `pytest.mark.parametrize` for cases
  that share the same setup and assertion. Cover the bug or new behavior, the existing
  default when relevant, and boundaries that could change the result. See
  [`test_no_action_keep_indices`](tests/unittest/test_gym_env.py) for a focused
  parameterized test.
- Use `tests/integration/` for behavior that depends on simulator wiring or interactions
  across components. Exercise the public environment API when available. Keep native
  scenarios small, use explicit inputs or seeds, and step only far enough to observe the
  behavior. Add a second reset when testing episode isolation or reuse.
- Put test-only setup and fixtures under `tests/`. Test the owning API directly. Keep
  notebook or benchmark smoke tests focused on the workflow they are meant to exercise.
  Keep optional RLlib and training imports out of default test discovery. See the
  separate [benchmark smoke tests](benchmarks/benchmark_smoke_tests.py) and their CI
  job.
- Prefer small fixtures and observable outcomes. Avoid duplicate coverage, real-time
  sleeps, and training runs in the default suite. Use `--durations=10` when adding or
  changing simulation-heavy tests. Use coverage reports to spot untested behavior in
  changed code.
- Tests should be deterministic unless randomization behavior is part of the test
  scope.

## Documentation and PRs

- Write API reference material in source docstrings and type annotations. Use
  Google-style docstrings for public interfaces. For a new module to get its own
  generated API reference page, list its public names in a nonempty `__all__`.
  Reserve top-level docs navigation changes for material that spans multiple features.
- Put user-facing walkthroughs in `examples/*.ipynb`. Explain the setup and major steps
  in Markdown cells, then show how to use the public API. Keep the default path quick
  and make expensive evaluations or training optional. See the [space-to-space imaging
  notebook](examples/space_to_space_rso_imaging.ipynb).
- Clear code-cell outputs and execution counts before committing a changed notebook.
  For example, run `jupyter nbconvert --clear-output examples/your_notebook.ipynb`.
  Sphinx can execute output-free notebooks in CI, so check the default path from a
  fresh kernel.
- Add user-facing changes to the Development section of
  [`docs/source/release_notes.rst`](docs/source/release_notes.rst). Lead with what the
  change enables or fixes. Link the API or notebook for details.
- Keep the diff scoped to the issue. If you discover an unrelated problem, open a
  separate issue for it and leave the fix out of the current PR. Keep local artifacts
  and generated build output out of commits. Use `[#NNN] Short imperative summary`
  with a subject of at most 72 characters.
- In PR descriptions and user-facing docs, write for someone coming to the issue fresh.
  Open with the problem or use case and why it matters. Describe what changes for users
  or callers in plain language. Include technical details where they help the reader
  understand a decision, a trade-off, or a behavior to verify.
- Follow the existing [PR template](.github/pull_request_template.md). Open a GitHub
  issue if the work has none, then link the issue in the PR. State what actually ran,
  including any relevant skips or checks you could not run. Include timings when
  runtime is part of the change.
