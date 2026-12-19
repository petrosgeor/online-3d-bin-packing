# Online 3D bin packing

Boxes arrive one at a time. The agent sees a limited number of upcoming
boxes and decides which one to pack next and where to place it. Once
placed, a box cannot move.

The goal is to fill as much of a single bin as possible. Every placement
of a given box adds the same volume, but a gap left between boxes may
be too narrow for anything that arrives later.

**How far ahead should the agent search, and which decisions can it
leave to a learned policy?**

We use approximate policy iteration to estimate how much more of the
bin the agent will fill after a placement. We distill two policies
from these estimates, one to select a box and one to place it.

![The planner chooses one of ten boxes. The selected box appears in red in the buffer and as it lands on the pallet.](assets/packing.gif)

*Red marks the selected box in the buffer and its placement on the pallet.*

With ten boxes in the buffer, searching over the next three box choices
gave **74.83%** mean fill. Letting the learned selector make the third
choice gave **74.87%** and cut the maximum leaf count from 1,000 to 100.

We batch independent bins, candidate placements and search branches on
the GPU using PyTorch.

[Implementation](src/binpack3d/) · [Run the experiments](experiments/README.md)

## Problem formulation

At step $t$, the agent observes state $s_t$ and chooses action $u_t$.

$$
s_t = (b_t, q_t), \qquad u_t = (u_t^1, u_t^2).
$$

The packing $b_t$ records the positions and dimensions of boxes in the
bin. The **lookahead** $k$ determines how many boxes the agent sees.
The buffer $q_t=(q_t^1,\ldots,q_t^k)$ lists their dimensions in
arrival order.

The **selection window** $m$ limits the choice to the first $m$ boxes
($1 \leq m \leq k$). The agent chooses a box index $u_t^1$ and a
placement $u_t^2$. The remaining boxes keep their order and a new box
enters the back of the buffer.

| Setting | Visible boxes | Decision |
|---|---:|---|
| $k=6, m=1$ | 6 | Where to place the first box |
| $k=m=10$ | 10 | Which box to pack and where to place it |

### Candidate placements

Viewed from above, the corners of the bin floor and packed boxes give
us a finite set of points. We discard duplicates and corners covered
by a later box. Aligning each of the incoming box's four bottom corners
with a point gives four possible footprints.

![At point p, two of four possible footprints extend beyond the bin. Of the two legal footprints, one lands on a packed box and the other on the floor.](assets/candidates.png)

The box drops vertically until it touches the floor or the highest box
beneath its footprint. We discard placements outside the bin. Boxes
cannot rotate. The model allows overhangs and ignores stability.

### Objective

The reward is the fraction of the bin's volume occupied by the new box.

$$
r_t = r(s_t,u_t) = \frac{\operatorname{vol}(q_t^{u_t^1})}{\operatorname{vol}(\text{bin})}.
$$

The episode ends when none of the first $m$ boxes has a legal candidate
placement, even if a box could fit elsewhere. The rewards sum to the
final fill ratio. With $\tau$ denoting the last placement, we seek a
policy $\mu$ that maximizes expected fill.

$$
\max_\mu \mathbb{E}_\mu \left[\sum_{t=0}^{\tau} r_t\right]
$$

## Approximate policy iteration

Our approach follows Bertsekas’s treatment of approximate policy
iteration and rollout [\[1\]](#references). We learn a value function
through successive rounds of policy evaluation and improvement. During
planning, we use the same function to estimate the fill remaining
beyond the search and rollout horizon.

### Afterstate value

The placement is deterministic. Only the next arrival is uncertain.

$$
s_t \xrightarrow{\text{place box}} x_t \xrightarrow{\text{new arrival}} s_{t+1}
$$

The **afterstate** $x_t=h(s_t,u_t)$ contains the updated packing and
the $k-1$ boxes left in the buffer. Its value is the expected fill
gained **after** the current placement under policy $\mu$.

$$
V^\mu(x_t) = \mathbb{E}_\mu\left[\sum_{j=t+1}^{\tau} r_j \,\middle|\, x_t\right].
$$

This expectation already averages over the next arrival, so we can
compare placements without sampling a new box for each one.

### Policy evaluation and improvement

A [Transformer](src/binpack3d/policy_iteration/value.py) $V_\theta$
predicts the remaining fill from the afterstate. It treats packed
boxes as an unordered set and encodes how many placements each box
in the buffer must wait before it becomes selectable.

At iteration $n$, the greedy policy adds the immediate reward of each
legal action in $U(s)$ to the predicted remaining fill.

$$
\mu_n(s) = \underset{u\in U(s)}{\arg\max}
\left[r(s,u)+V_{\theta_n}(h(s,u))\right]
$$

With $m=1$, every action places the same box, so only the predicted
afterstate value affects the choice.

Starting from random weights, we repeat two steps.

1. **Policy evaluation.** Collect trajectories under $\mu_n$. For each
   afterstate, the target is the subsequent fill $y_t=\sum_{j=t+1}^{\tau}r_j$.
   If a trajectory ends mid-episode, estimate the unobserved remainder
   with the current network. Fit $V_\theta$ to these targets in one pass
   over the data using mean squared error.
2. **Policy improvement.** Use the updated value network in the greedy
   rule above to obtain $\mu_{n+1}$.

## Learning the placement and selection policies

With $m$ feasible boxes and about $P$ placements per box, the greedy
rule requires roughly $mP$ value predictions. We can split the decision
into two parts. For a box $i$ and placement $c$, define

$$
Q_\theta(s,i,c) = r(s,(i,c)) + V_\theta(h(s,(i,c))).
$$

The inner maximization compares legal placements $U_2(s,i)$ for a given
box. The outer one compares selectable boxes $U_1(s)$ with at least
one legal placement.

$$
\max_{i\in U_1(s)} \max_{c\in U_2(s,i)} Q_\theta(s,i,c).
$$

![The placer trains first and supplies proposals for the second value network. At inference the selector acts first.](assets/training.png)

### Placer

We train a value network with $k=10, m=1$ and use its placement scores
to train the **placer** $\mu_\phi^2(s,i)$. The placer marks box $i$ in
the input, encodes the state once and scores all candidate placements
through cross-attention.

### Selector

We freeze the placer and train a second value network with $k=m=10$.
During policy iteration, the placer proposes one placement
$c_i=\mu_\phi^2(s,i)$ per feasible box. The value network scores the
proposals to select a box, then scores every legal placement of that box.

$$
\begin{aligned}
i^* &= \underset{i\in U_1(s)}{\arg\max}\ Q_\theta(s,i,c_i),\\
c^* &= \underset{c\in U_2(s,i^*)}{\arg\max}\ Q_\theta(s,i^*,c).
\end{aligned}
$$

This reduces the cost to about $m+P$ value predictions. Only the first
stage supplies training scores for the **selector** $\mu_\psi^1(s)$.

### Policy distillation

We apply a softmax with temperature 0.003 to the value-based scores
so nearly tied choices receive similar weights. Each policy minimizes
the KL divergence from this target distribution to its own.

The **base policy** $\mu$ selects and places a box without calling
the value network.

$$
u^1=\mu_\psi^1(s), \qquad u^2=\mu_\phi^2(s,u^1)
$$

## Planning

Rollout [\[1\]](#references) evaluates a decision by simulating how a
base policy would continue from it. We can search over several decisions
before handing control to the base policy.

For a planning horizon of $T=\ell+H$ placements, we search over the
first $\ell$ decisions (**search depth**). From each leaf, the base
policy simulates the next $H$ decisions (**rollout horizon**). We use
the mean training dimensions for each unknown arrival, giving a cube
with 0.25 m sides.

![Two search steps branch into four paths. Each path continues for two policy steps and ends with a value estimate.](assets/planning.png)

The planner adds the fill gained along each path to the predicted
remaining fill. It executes the first action of the best path and
replans when the next box arrives.

In **box-order search**, each branch corresponds to one feasible box
and the placement proposed for it. We skip the placement refinement
used during training. During rollout the selector picks one box per
step and the same placer decides where it goes.

With up to $m$ choices per step, searching all $T$ decisions gives at
most $m^T$ leaves. Switching to the base policy after $\ell$ decisions
reduces that bound to $m^\ell$. Each rollout step still runs both
networks.

## Results

We draw each box dimension independently and uniformly from 0.1 to 0.4 m.
The pallet floor measures 1.2 × 0.8 m. Each entry is the mean fill over
256 episodes with fixed box sequences for each setting.

### Placement only · $k=6$, $m=1$

The agent sees six boxes and must place the first. We train a value
network for 400 iterations at each bin height. At $H=0$ the agent
chooses the highest-scoring placement. For $H>0$ it keeps up to eight
top placements and simulates $H$ more steps from each using the same
greedy value-based policy.

| Rollout horizon $H$ | 1 m bin | 2 m pallet |
|---:|---:|---:|
| 0 | 62.7% | 64.0% |
| 1 | 65.0% | 66.2% |
| 2 | 66.1% | 67.3% |
| 3 | 66.9% | 67.9% |
| 4 | 67.5% | 68.3% |

The first simulated placement accounts for about half the gain from four
rollout steps at both heights.

### Policy distillation · $k=10$

On the 2 m pallet, we compare each distilled policy with the value-based
policy that supplied its training scores.

| Decision | Selection window | Value-based policy | Distilled policy |
|---|---:|---:|---:|
| Placement | $m=1$ | 64.64% | 64.60% |
| Box selection with the same frozen placer | $m=10$ | 71.87% | 68.97% |

The placer came within 0.04 percentage points of its teacher. The
selector fell short by 2.90 points. Can we still use it to choose
boxes further down the search tree?

### Box order · $k=m=10$

At $T=2$ and $T=3$, we replace the last search decisions with choices
made by the selector. The placer stays fixed.

| Horizon $T$ | Search depth $\ell$ | Rollout steps $H$ | Max. leaves | Mean fill |
|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 10 | 71.87% |
| 2 | 2 | 0 | 100 | 73.58% |
| 2 | 1 | 1 | 10 | 73.37% |
| 3 | 3 | 0 | 1,000 | 74.83% |
| 3 | 2 | 1 | 100 | 74.87% |
| 3 | 1 | 2 | 10 | 74.22% |

At $T=3$, the selector could take over the third choice with little
change in fill. Giving it the second choice as well reduced mean fill
by 0.65 percentage points. The search and rollout runs used different
GPUs, so we cannot compare their runtimes directly.

Next we search only the first choice and increase the rollout horizon.
Mean fill rose from 71.87% at $H=0$ to 75.37% at $H=5$, then levelled
off. The highest mean was **75.44%** at $H=7$, the setting shown in
the animation.

<p align="center">
  <img src="assets/rollout.png" width="510" alt="At search depth one, mean fill rises with rollout horizon and levels off near 75% after five steps.">
</p>

### Does planning help more under distribution shift? · $k=m=10$

We change the shape of each box in the evaluation sequences while
preserving its volume. For a box with side lengths $(d_x,d_y,d_z)$,
we transform each side as

$$
d_i' = g\left(\frac{d_i}{g}\right)^\beta,
\qquad g = (d_x d_y d_z)^{1/3}.
$$

At $\beta=0$ every box is a cube. The dashed line at $\beta=1$ marks
the training distribution. Larger values make boxes more elongated.
We keep the selector, placer and value network fixed. The planner
still uses a 0.25 m cube for each unknown arrival.

![Mean fill and gain over the base policy as boxes become more elongated. Wireframes show the same box at each value of beta.](assets/shape-shift.png)

All three planners beat the base policy across all five distributions.
Their advantage did not consistently grow under distribution shift.

As boxes became more elongated, replacing the learned selector with
one-step value-based selection became more useful. From $\beta=1$ to
$\beta=1.75$, the gain rose from 2.90 to 3.90 percentage points.
Over the same range, the additional gain from searching three steps
instead of one fell from 2.96 to 1.71 percentage points.

## References

[1] D. P. Bertsekas,
*[Rollout, Policy Iteration, and Distributed Reinforcement Learning](https://web.mit.edu/dimitrib/www/dp_rollout_book.html)*.
Athena Scientific, 2020.

## Author

Peter Georgoulas Wraight

[GitHub](https://github.com/petrosgeor) · [petrosgw00@gmail.com](mailto:petrosgw00@gmail.com)
