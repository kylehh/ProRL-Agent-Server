# Native ProRL patches for the Dynamo RL recipe

This branch is ProRL as the Dynamo RL recipe runs it. In that recipe, Miles trains with ProRL rollouts served by Dynamo, and the agent is Claude Code on Terminal-Bench tasks through Harbor. A recipe can clone this branch instead of rebuilding the same tree from a base commit and 12 patch files.

- **Base:** `2c8c88a7` (`warnold/dynamo-miles-nvfp4`). It is upstream `stable` at `6a1ead6b` plus William Arnold's commits `933da722` and `2c8c88a7`.
- **Commits 1–12:** one per patch, in the order the recipe applies them. Each patch is applied unchanged with `patch --fuzz=0 -p1`, and each commit message gives the patch's source and SHA256.
- **Commit 13** updates the tests these patches broke. It changes only files under `tests/`.
- **Commit 14** adds this file.
- **Parity:**
  - After commit 12, the tree is byte-identical (all 212 files) to the recipe's CPU-image build with both optional patches. Commits 13 and 14 leave `src/` unchanged.
  - After commit 5, the recipe's 104-file source manifest for the native reconstruction matches.

## Patches

| # | Commit | Patch | SHA256 | Author | Source | What it does |
|---|---|---|---|---|---|---|
| 1 | gateway: share one token budget per rollout session | `prorl-native-budget-interrupt` | `b502f23a…` | William Arnold | native | One token budget per rollout session, shared by all gateways through a file-locked ledger. When it runs out, the agent's process group is interrupted |
| 2 | rollout: keep session results on disk, compressed, and release them from memory | `prorl-native-evidence` | `ecd1c0c1…` | William Arnold | native | Results are written zstd-compressed and dropped from memory once on disk; the budget stop reason is recorded |
| 3 | gateway: map Claude Code sessions to Dynamo request identity | `prorl-native-request-identity` | `54a8d90a…` | William Arnold | native | Dynamo identity headers, upstream retries and timeouts, per-request budget reservation, Dynamo program release |
| 4 | slime_bridge: support Miles' class-based async rollout API | `prorl-native-bridge` | `8cd4cdaf…` | William Arnold | native | Admission limits, dynamic-sampling discards, routed-expert replay, weight versions |
| 5 | gateway: add the dynamo-native engine | `prorl-native-native-engine` | `57f46ea3…` | William Arnold | native | Uploads request metadata; the cache-hit count is authoritative in usage |
| 6 | gateway: let the engine decode generate responses | `prorl-generate-decoder` | `ca806982…` | Kyle Huang | overlay | Lets the dynamo-native engine decode Dynamo's SSE stream |
| 7 | slime_bridge: give Miles samples per-call weight versions | `prorl-andy-miles-sample` | `c4671b5b…` | Kyle Huang | overlay | Builds Miles' `WeightVersionsPerCall` (contract of `AndyDai-nv/miles@a81072ab`) |
| 8 | gateway: release the budget reservation of a refused request | `prorl-context-refusal` | `06ed4346…` | Kyle Huang | overlay | A request refused before any token gives back its budget reservation |
| 9 | trajectory: keep per-call engine data in prefix-merged chains | `prorl-prefix-merging-calls` | `29437109…` | Kyle Huang | overlay | Per-call weight versions for merged traces |
| 10 | agent: add a host execution hook for SDK harnesses | `prorl-host-harness` | `1bc1c687…` | Kyle Huang | overlay | Host-side SDK harnesses; CLI harnesses keep the original loop |
| 11 | slime_bridge: scale GRPO std normalization by the whole group's std | `prorl-grpo-full-group-scale` | `13c2df83…` | William Arnold | optional | Fixes the 1e-6 std fallback that gave one failed trajectory an advantage of −1,000,000. Adds a test |
| 12 | slime_bridge: train on sessions stopped by a policy horizon | `prorl-train-policy-truncations` | `249cb195…` | William Arnold | optional | Sessions stopped by the token budget or by Harbor's agent horizon become `TRUNCATED` samples that keep their loss mask. Adds tests |

Sources:
- **native:** William's native ProRL patch in `NVIDIA-dev/warnold-dynamo-rl-recipes@53224cbc` (SHA256 `546a6777…`). The recipe splits it into five groups (`recipe/prorl/prorl-native-*.patch`, listed in `prorl-native-patches.json`).
- **overlay:** the recipe's integration overlays (`recipe/prorl/prorl-*.patch`), first written for its Qwen3-4B recipe.
- **optional:** `integration/prorl-miles-nvfp4/*.patch` in William's repository at `53224cbc`. The recipe pins their SHA256s (patch series rows 90 and 91).

Each commit message has the full SHA256.

## The optional patches change training

Commits 11 and 12 change what the trainer learns from. The recipe's recorded run applied both. For stock behaviour, build from commit 10 or revert them.

Commit 12 relies on the marker `polar_budget_terminal`, which commit 1 writes.

## Dependencies

Commit 2 needs `zstandard` and commit 4 needs `numpy`. Neither is in `pyproject.toml`; the recipe installs both from its lock file.

## Tests

`pytest tests` gives 186 passed and 3 failed. This was run on CPU, Python 3.12, with `numpy` 2.5.4 and `zstandard` 0.25.0.

**The 3 failures are upstream's.** They fail the same way on the base and on current upstream `stable` (`ff9a8360`), because their expectations don't match upstream's own code. This branch does not touch them:
- `test_api.py::test_dashboard_has_no_submit_or_templates`: `/api/templates` still serves JSON.
- `test_harbor_rubric.py::test_judge_prompt_calibrates_trace_behavior_without_step_assumptions` and `test_non_per_request_builder_uses_same_trace_behavior_calibration`: the judge prompt lacks the text they look for.

**Commit 13 fixes the 8 tests that commits 1–12 broke:**
- **Prompt logprobs (commit 5):** Dynamo requests no longer ask for prompt logprobs, and get a random seed when the client sends none. `test_engine.py` and `test_proxy.py` now expect that, and a new test checks that an explicit seed is kept.
- **New `Sample` fields (commit 4):** the bridge passes `weight_versions` and `rollout_routed_experts` to the trainer's `Sample`, and the test `FakeSample` in `test_adapter.py` now accepts both. This fixes five tests, including commit 12's three new tests.
- **Log-prob arguments (commit 4):** `_extract_rollout_log_probs` takes `response_ids` instead of `response_len`, and `test_engine_trajectory_equivalence.py` now passes it.

**Compared with the base `2c8c88a7`:**
- On the base alone, three test modules don't import: `2c8c88a7` uses `polar.gateway.identity`, which commit 3 adds.
- `test_per_request_builder.py::test_per_request_builder_emits_one_trace_per_completion` fails on the base and passes here.
- Commit 11's new test passes.

The recipe's own ProRL tests live in the recipe repository, not here.
