# Meeting Notes — RL Workshop Revisions

**Objective:** Revise the Reinforcement Learning explanation and examples to make the comparison with traditional Bellman optimization clearer and mathematically consistent.

## 1. Bellman Equations & Mathematical Explanation

- Add **Bellman Value Iteration** and explicitly connect it to the **Bellman Optimality Equation**.
- Clarify the meaning of the **maximum operator**: optimization over available actions, not over realized future outcomes.
- Use an expectation involving $V^*$ rather than introducing $Q^*$ unnecessarily.
- Define $V^*$ intuitively in terms of the expected gain from a state.
- Use **capital letters for random variables** consistently.
- Change the formulation to a **finite-horizon problem**.

## 2. Gridworld Example

- Clearly distinguish **traditional Bellman Value Iteration** from **Reinforcement Learning**.
- Show how both approaches handle the same Gridworld problem.
- Compare **one individual update step** rather than complete learning runs.
- Emphasize the difference:
  - **Value Iteration:** Uses known transition probabilities and rewards.
  - **RL:** Learns from observed transitions and rewards.

## 3. Portfolio Management Example

- Restrict the example to **two investment periods**.
- Hold the portfolio for **six months** before making a reallocation decision.
- Use a **finite investment horizon**.
- Explain the decision process through portfolio allocation, observed returns, and subsequent rebalancing.
- Keep the example simple enough to connect directly to the Gridworld illustration.

## 4. Important Mathematical Clarification

$V^*$ generally represents the **maximum expected cumulative reward over the remaining horizon**, not simply the expected gain in one period.

For the two-period example, the finite-horizon Bellman equation can be written as:

$$
V_t^*(s) = \max_{a \in \mathcal A(s)} \mathbb E\left[R_t + V_{t+1}^*(S_{t+1}) \mid S_t=s,\, A_t=a\right]
$$

with $t=0,1$ and $V_2^*(s)=0$, assuming undiscounted rewards.

**Central takeaway:** Both approaches are connected to the Bellman optimality principle. The crucial distinction is whether the environment's dynamics are known and used for planning, or whether value estimates are learned through experience.

This should be the organizing principle for the revised Gridworld and portfolio examples.
