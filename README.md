# Online 3D bin packing

Boxes arrive one at a time. Once placed, a box cannot move. The goal is to
pack as much volume as possible into a single bin. How far ahead should
the agent plan, and which decisions can it leave to a learned policy?

![The planner chooses one of ten boxes. The selected box appears in red in the buffer and as it lands on the pallet.](assets/packing.gif)

*Red marks the selected box. In this episode, the planner packed 96 boxes and filled 75.1% of the bin.*

[PyTorch implementation](src/binpack3d/) · [Run the experiments](experiments/README.md)

## Which box, and where?

The **lookahead** $k$ is the number of boxes visible in the buffer. The
**selection window** $m$ limits the choice to the first $m$ boxes, with
$1 \leq m \leq k$.

Each action $u=(u^1,u^2)$ specifies **which box** to pack ($u^1$) and
**where to place it** ($u^2$). With $m=1$, the agent must pack in arrival
order. With $m=k$, it can choose any visible box.

Boxes keep their original orientation and drop straight down until they
touch the floor or another box. The model allows overhangs and ignores
stability.

## Planning

We use approximate policy iteration to learn an **afterstate value function**
$V_\theta$. It predicts how much more of the bin the agent can fill after a
given placement.

The planner looks ahead $T=\ell+H$ placements. It compares alternatives for
the first $\ell$ decisions (**search depth**). On each branch, a policy
$\mu$ then chooses one action per step for another $H$ decisions
(**rollout horizon**). Unknown arrivals are represented by a box of mean size.

![Two search steps branch into four paths. Each path continues for two policy steps and ends with a value estimate.](assets/planning.png)

The planner adds the fill gained along each path to the predicted remaining
fill. It executes only the first action of the best path and replans when
the next box arrives.

## Results

We draw each box dimension independently and uniformly from 0.1 to 0.4 m.
The pallet floor measures 1.2 × 0.8 m. Each entry is the mean fill over
256 episodes with fixed box sequences for each setting.

### Placement only · $k=6$, $m=1$

The agent sees six boxes and must place the first. For each bin height we
train a value network for 400 iterations of approximate policy iteration.
At $H=0$ the greedy policy scores
each placement by its immediate fill plus $V_\theta$. For $H>0$ we keep
the eight highest-scoring placements (or fewer if necessary) and simulate
$H$ more placements from each using the same greedy policy.

| Rollout horizon $H$ | 1 m bin | 2 m pallet |
|---:|---:|---:|
| 0 | 62.7% | 64.0% |
| 1 | 65.0% | 66.2% |
| 2 | 66.1% | 67.3% |
| 3 | 66.9% | 67.9% |
| 4 | 67.5% | 68.3% |

The first simulated placement accounts for about half the gain from four
rollout steps at both heights.

### Box order · $k=m=10$

On the 2 m pallet, the agent can choose any of ten boxes. We distill two
policies from value networks. A **placer** proposes one placement per
feasible box. Search compares these proposals. During rollout, a **selector**
picks one box and the same placer decides where it goes.

| Horizon $T$ | Search depth $\ell$ | Rollout steps $H$ | Max. leaves | Mean fill |
|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 10 | 71.87% |
| 2 | 2 | 0 | 100 | 73.58% |
| 2 | 1 | 1 | 10 | 73.37% |
| 3 | 3 | 0 | 1,000 | 74.83% |
| 3 | 2 | 1 | 100 | 74.87% |
| 3 | 1 | 2 | 10 | 74.22% |

At $T=3$, letting the selector make the last choice reduced the maximum
leaf count from 1,000 to 100 with little change in fill. Giving it the
second choice as well reduced fill to 74.22%.

With search limited to the first choice, mean fill rose from 71.87% at
$H=0$ to 75.37% at $H=5$. It peaked at **75.44%** at $H=7$, the setting
shown in the animation above.

<p align="center">
  <img src="assets/rollout.png" width="510" alt="At search depth one, mean fill rises with rollout horizon and levels off near 75% after five steps.">
</p>
