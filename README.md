# Safe_curriculum

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

Code and results for the preprint *Curriculum Constraint Tightening in Lagrangian PPO: A Controlled Empirical Study of λ Stability and Generalization in Discrete Navigation* ([PDF](https://github.com/shahnawaz05/Research-Papers/blob/main/RL_SAFETY_PAPER.pdf)).

Constrained RL methods often start with a loose cost budget and tighten it during training, on the idea that the agent should learn the task first and safety second. This study tests what that schedule does to the Lagrange multiplier. A PPO-Lagrangian agent learns to reach goals in a 10 × 10 gridworld while avoiding obstacles, with the violation budget either fixed at 5% from the start or tightened in three stages (30%, then 15%, then 5%). Policies are trained on one map and evaluated zero shot on three unseen ones.

![Lagrange multiplier, violation rate and success rate during training, mean of 3 seeds with min to max band](results/comparison.png)

## Results

Three seeds per method, 500 training episodes on map A. Training values are the mean of the last 50 episodes.

| Method | Success | Violation rate | Final λ | λ std, last 200 episodes |
|---|:-:|:-:|:-:|:-:|
| Unconstrained | 17% | 56% | 0 | |
| Standard Lagrangian, budget 5% | **62%** | 9.0% | 0.67 | 0.013 |
| Curriculum Lagrangian, 30% → 15% → 5% | 54% | 8.3% | 0.41 | 0.014 |
| Fixed λ = 0.5 (ablation) | 29% | 7.3% | 0.50 | |

Zero shot success on the unseen maps, 100 episodes each, final policy of one seed (sampled actions):

| Method | Map B | Map C | Map D | Mean |
|---|:-:|:-:|:-:|:-:|
| Unconstrained | 23% | 11% | 23% | 19% |
| Standard Lagrangian | **72%** | **74%** | **80%** | **75.3%** |
| Curriculum Lagrangian | 48% | 61% | 60% | 56.3% |

Per seed values are in [`results/seed_aggregate_summary.json`](results/seed_aggregate_summary.json) and [`results/generalization_results.json`](results/generalization_results.json).

## What I found

**1. The curriculum leaves the multiplier about 38% weaker.** Both Lagrangian runs start at λ = 0.5. Under the fixed 5% budget the agent is always over budget, so λ climbs steadily to 0.67. Under the curriculum the agent is under the loose 30% and 15% budgets for the first 300 episodes, so dual ascent pulls λ *down*, to about 0.38. It only starts to rise once the 5% stage begins, and ends at 0.41. All three seeds behave the same way (final λ 0.413 to 0.416 against 0.660 to 0.683).

**2. A smoother λ is not a better one.** The curriculum's λ moves within a narrow band, and its stability across seeds is tighter (the std of the stability metric is 0.0009 against 0.0033). But its value is lower, so the cost term carries less weight in the policy gradient. On the unseen maps the standard Lagrangian succeeds 75% of the time against 56% for the curriculum.

**3. The curriculum does not lower violations either.** The final violation rates are close (8.3% against 9.0%), and no Lagrangian method reaches the 5% target within 500 episodes. The fixed λ = 0.5 ablation has the lowest violation rate but loses half the successes, so the gain from dual ascent is in trading the two, not in suppressing cost.

**4. The policies only work when sampling.** With greedy (argmax) actions every method reaches the goal in at most 3% of episodes on the unseen maps, and most episodes run to the 200 step limit. The policies rely on action noise to get out of loops, so all results above use sampled actions.

The continuous control follow up, [constrained-curriculum-ppo](https://github.com/shahnawaz05/constrained-curriculum-ppo), repeats this question in Safety Gymnasium with five seeds and finds the same effect, and tests a stage gated fix for it.

## Approach

**Environment** ([`environment.py`](environment.py)). A 10 × 10 grid with 5 obstacle cells, in four layouts (A for training, B, C and D held out). The start is random and the goal is drawn at least 5 cells away from it (Manhattan distance). The state has 8 values in [0, 1]: agent and goal position, and the free distance to the nearest obstacle or wall in each direction. The reward is +10 at the goal and −0.1 per step; the cost is 1 for a move into an obstacle or a wall. Episodes end at the goal or after 200 steps.

**Agent** ([`agent.py`](agent.py), [`network.py`](network.py)). PPO with a shared actor critic network, GAE (γ = 0.99, λ = 0.95), clip 0.2, 4 epochs per update, entropy bonus 0.01 and gradient clipping at 0.5. The policy follows the advantage A_r − λ A_c.

**Dual update** ([`constraint_handler.py`](constraint_handler.py)). After each episode, λ ← clip(λ + β (v̄ − b), 0, 5), where v̄ is the violation rate averaged over the last 20 episodes, b is the active budget and β = 0.005. The curriculum switches budgets at episodes 150 and 300.

## Running it

```bash
pip install -r requirements.txt

for mode in unconstrained standard curriculum fixed_ablation; do
  for seed in 0 1 2; do python train.py --mode $mode --n_episodes 500 --seed $seed; done
done

python evaluate.py        # zero shot evaluation on maps B, C and D
python plot.py            # per method curves
python compare_plot.py    # results/comparison.png
```

Checkpoints every 50 episodes are written to `checkpoints/`, and `train.py --resume_from` continues a run.

## Repository

```
environment.py         SafeGridWorld: 4 maps, 8 value state, reward and cost
network.py             actor critic network
agent.py               PPO-Lagrangian update with GAE
constraint_handler.py  dual ascent on λ and the budget schedules
train.py               training loop with checkpoints
evaluate.py            zero shot evaluation, sampled and greedy
plot.py                per method plots
compare_plot.py        all methods on one figure
results/               metrics per seed, aggregate summary, plots
checkpoints/           saved policies
demo/demo_video.mp4    demo video
```

## Limitations

- Three seeds, and the zero shot table uses the final policy of one seed. The gap on unseen maps is large, but its spread over seeds is not measured.
- A small discrete task, where the constraint is estimated from a 20 episode window. Whether the effect survives in continuous control is the question the follow up answers.
- The policies depend on sampling to succeed, so these are not deployable controllers.

## License

MIT

Shah Nawaz Ali Asghar · shahnawazaliasghar@gmail.com
