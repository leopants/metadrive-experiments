# Learning to drive in MetaDrive

This repo tries out modern ways of training a driving policy, on a small scale, and tests whether they help.

Everything happens in [MetaDrive](https://github.com/metadriverse/metadrive), an open-source driving simulator. A car has
to follow a route through randomly generated roads with other traffic. MetaDrive comes with a driver that was trained
with reinforcement learning (PPO). That driver, "the expert", is good but far from perfect: it completes about three out
of four drives without a mistake. It also has an unfair advantage, because it reads the exact positions and speeds of
nearby cars from the simulator.

**The question: can other training methods match or beat the expert, even without that advantage?**

| Experiment | Idea | Outcome |
|---|---|---|
| **Imitation** (DAgger) | Teach a policy that sees only a camera, a lidar, its own state and the route to copy the expert. Start from expert drives that passed the test. | Matches the expert: 78.6% of drives passed |
| **Reinforcement learning** (GRPO) | Keep training the expert itself, rewarding nothing but a fully clean drive. | No clear gain |
| **World models** | Learn to predict what happens next, then drive using what that model learned. Compare reconstructing the scene with predicting only its embedding (JEPA). | Reconstruction beats JEPA, but both fall short of plain imitation |

The code is about 1,100 lines of Python, written to be read. MetaDrive is used as a library, unmodified.

## Results

An episode passes only if the car arrives with **no infraction at any step**: no collision, no solid or yellow line
crossed, never off the road ([`verifier.py`](driving/verifier.py)). The result is binary, so there is no shaped reward
to exploit. All policies drive the same 1,000 held-out scenarios.

| Policy | Sees | Pass | vs expert | vs noisy expert |
|---|---|---|---|---|
| IDM (rule-based) | simulator state | 61.9% | 94 / 229, p < 0.001 | 75 / 231, p < 0.001 |
| PPO expert | simulator state | 75.4% | - | 55 / 76, p = 0.08 |
| PPO expert with its own action noise | simulator state | 77.5% | 76 / 55, p = 0.08 | - |
| GRPO | simulator state | 76.6% | 31 / 19, p = 0.12 | 58 / 67, p = 0.47 |
| **DAgger, best-of-8 labels** | camera, lidar, route | **78.6%** | 87 / 55, p = 0.009 | 89 / 78, p = 0.44 |

The "noisy expert" is the expert with its own action noise, the stronger of the two baselines.
"87 / 55" means 87 scenarios only the row's policy passed and 55 only the baseline passed; p is from the exact McNemar
test on those.

- **DAgger matches the expert without its privileged input.** It beats the deterministic expert, but not clearly the
  noisy one. No method here does.
- **Best-of-8 labels** means that the student first learns from expert drives that passed the test, chosen from 8 noisy
  attempts per scenario. On the first 300 scenarios it passes 76.0%, against 72.0% for plain DAgger (31 / 19, p = 0.12)
  and 69.7% for the expert.
- **GRPO** gave no clear gain.

### Reconstruction or JEPA?

Two world models share the same encoder layers and dynamics and differ in their training objective. One must reconstruct
camera, lidar and car state from its latent; the other (JEPA) only has to predict its own future embeddings. Each
encoder is then frozen, a small action head is trained on it, and the result drives 300 scenarios:

| Frozen encoder | Pass | Collisions |
|---|---|---|
| Random weights | 39.0% | 170 |
| JEPA | 50.0% | 91 |
| Reconstruction | 66.3% | 70 |
| *Trained end to end (DAgger, best-of-8)* | *76.0%* | *54* |

Reconstruction learned far more useful features (72 / 23 against JEPA, p < 0.001), but neither comes close to training
end to end. One difference besides the objective: the reconstruction model's action head also trains its encoder, while
the JEPA's does not, so only the JEPA is purely self-supervised.

## Limits

- **One training run per method.** Differences of 1-2 points could be training noise.
- **The evaluation scenarios were reused during development**, which favours the best variant. On scenarios 300-999 its
  lead over the deterministic expert is 1.8 points (p = 0.21).
- **The simulator is not fully deterministic.** Repeating an evaluation changes about 3-4% of the outcomes, and moved
  the pass rates above by up to 1.1 points.
- The models are small and trained on about 210,000 frames, so this says little about either approach at scale.
- **Not included here:** frame stacking, branching from the student's failures, larger world models with a spatial
  latent (the best frozen encoder, a JEPA, passed 72.7%) and fine-tuning from it. None beat the best student. Their
  outcomes are in [`results/per_seed.csv`](results/per_seed.csv), under `dagger_v2` to `v5`, `frozen_wm_v2` and
  `frozen_jepa_v2`.

## Run it

Needs Python 3.11, [uv](https://docs.astral.sh/uv/) and a machine that can render off screen. Built on an Apple M4 with
16 GB; CUDA is picked up if present but untested.

```bash
uv sync && source .venv/bin/activate
python -m metadrive.pull_asset        # simulator assets
pytest
python -m driving.compare             # every pass rate and p-value above, from results/per_seed.csv
```

`compare` needs no simulator. Everything else writes to `runs/`; trained models are not in the repository. The defaults
are the settings of the reported runs, and times are for the M4.

```bash
python -m driving.evaluate idm expert expert_stochastic             # minutes

python -m driving.grpo --name main                                  # 1 h
python -m driving.dagger --name v1                                  # 2 h, plain DAgger
python -m driving.dagger --name v3 --best-of 8                      # 2 h
python -m driving.evaluate runs/grpo/main/best.pt runs/dagger/v3/student_r3.pt      # 2.3 h, mostly rendering

python -m driving.world_model wm                                    # 2-5 h, uses the drives recorded by v3
python -m driving.world_model jepa
python -m driving.world_model random                                # control: random encoder
python -m driving.evaluate runs/frozen/wm.pt --num-seeds 300
```

## Code

| File | |
|---|---|
| [`env.py`](driving/env.py), [`rollout.py`](driving/rollout.py) | Scenarios, camera and lidar; running episodes in parallel |
| [`verifier.py`](driving/verifier.py), [`evaluate.py`](driving/evaluate.py), [`compare.py`](driving/compare.py) | The test, scoring a policy, paired statistics |
| [`policies.py`](driving/policies.py) | Every policy network: the PPO expert, the student, and the world models' encoder |
| [`grpo.py`](driving/grpo.py) | Fine-tuning the expert |
| [`data.py`](driving/data.py), [`cloning.py`](driving/cloning.py), [`dagger.py`](driving/dagger.py) | Recorded drives, behaviour cloning, DAgger |
| [`world_model.py`](driving/world_model.py) | Both world models, and the action head on their frozen encoder |

## References

[DAgger](https://arxiv.org/abs/1011.0686) ·
[GRPO](https://arxiv.org/abs/2402.03300) ·
[World Models](https://arxiv.org/abs/1803.10122) ·
[Learning to Drive from a World Model](https://arxiv.org/abs/2504.19077) ·
[I-JEPA](https://arxiv.org/abs/2301.08243) ·
[VICReg](https://arxiv.org/abs/2105.04906) ·
[MetaDrive](https://arxiv.org/abs/2109.12674)
