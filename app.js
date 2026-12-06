// =========================================================================
    // 5x5 GRID WORLD ENVIRONMENT & SOLVERS
    // =========================================================================
    const ROWS = 5;
    const COLS = 5;
    const START = 20;
    const GOAL = 4;
    const LOSS = 14;
    const WALLS = new Set([7, 12, 17]);
    const LIVING_REWARD = -0.04;
    const ACTIONS = [
      { id: 0, arrow: `↑`, label: `Up`, dr: -1, dc: 0 },
      { id: 1, arrow: `→`, label: `Right`, dr: 0, dc: 1 },
      { id: 2, arrow: `↓`, label: `Down`, dr: 1, dc: 0 },
      { id: 3, arrow: `←`, label: `Left`, dr: 0, dc: -1 }
    ];

    // Shortest deterministic path from s20 to s4 (8 transitions -> gamma^7 on +1)
    const SAMPLE_PATH_TO_GOAL = [20, 15, 10, 5, 0, 1, 2, 3, 4];

    const appState = {
      slideIndex: 0,
      agentPos: START,
      selectedState: 20,
      selectedAction: 0,
      slipProb: 0.0,
      gamma: 0.92,
      alpha: 0.30,
      epsilon: 0.20,
      trajectory: [{ s: START, a: null, r: null }],
      episodeReturn: 0.0,
      lastStep: null,

      // Slide 6 toggle: deterministic vs stochastic
      policyMode: `deterministic`,

      // Slide 7 & 8a: V^pi / Q^pi mode
      valueMode: `V`,
      evalPolicyKind: `optimal_soft`, // 'random' | 'optimal_soft'

      // Slide 8b: Value iteration state
      viK: 0,
      viQ: createZeroQTable(),

      // Slide 9: DP vs RL comparison
      dpVsRlMode: `compare`,
      dpSweeps: 0,
      rlSampleCount: 0,

      // Slide 10 & 11: Live Tabular Q-learning state
      qlQ: createZeroQTable(),
      qlEpisodes: 0,
      qlReturns: [],
      qlVisitedPairs: new Set(),
      qlLastUpdate: null,
      qlAgentPos: START,
      qlEpisodeReturn: 0.0,
      qlStepsInEp: 0
    };

    function createZeroQTable() {
      const q = [];
      for (let s = 0; s < 25; s++) {
        q.push([0, 0, 0, 0]);
      }
      return q;
    }

    function isTerminal(s) {
      return s === GOAL || s === LOSS;
    }

    function isAccessible(s) {
      return s >= 0 && s < 25 && !WALLS.has(s);
    }

    function stateName(s) {
      return `s${s}`;
    }

    function stepDeterministic(s, dirIndex) {
      if (isTerminal(s) || WALLS.has(s)) {
        return { next: s, reward: 0 };
      }
      const r = Math.floor(s / COLS);
      const c = s % COLS;
      const act = ACTIONS[dirIndex];
      const nr = r + act.dr;
      const nc = c + act.dc;
      let next = s;
      if (nr >= 0 && nr < ROWS && nc >= 0 && nc < COLS) {
        const cand = nr * COLS + nc;
        if (!WALLS.has(cand)) next = cand;
      }
      let reward = LIVING_REWARD;
      if (next === GOAL) reward = 1.0;
      else if (next === LOSS) reward = -1.0;
      return { next, reward };
    }

    function getTransitionDist(s, a, slip) {
      if (isTerminal(s) || WALLS.has(s)) {
        return [{ next: s, reward: 0, prob: 1.0, role: `terminal` }];
      }
      if (slip <= 0.0001) {
        const res = stepDeterministic(s, a);
        return [{ next: res.next, reward: res.reward, prob: 1.0, role: `intended` }];
      }
      const leftDir = (a + 3) % 4;
      const rightDir = (a + 1) % 4;
      const branches = [
        { dir: a, prob: 1 - slip, role: `intended` },
        { dir: leftDir, prob: slip / 2, role: `side` },
        { dir: rightDir, prob: slip / 2, role: `side` }
      ];
      const merged = new Map();
      for (const b of branches) {
        const res = stepDeterministic(s, b.dir);
        const key = `${res.next}:${res.reward}`;
        if (!merged.has(key)) {
          merged.set(key, { next: res.next, reward: res.reward, prob: b.prob, role: b.role });
        } else {
          const prev = merged.get(key);
          prev.prob += b.prob;
          if (b.role === `intended`) prev.role = `intended`;
        }
      }
      return Array.from(merged.values());
    }

    function sampleTransition(s, a, slip) {
      const dist = getTransitionDist(s, a, slip);
      const u = Math.random();
      let acc = 0;
      for (const item of dist) {
        acc += item.prob;
        if (u <= acc) return { next: item.next, reward: item.reward };
      }
      const last = dist[dist.length - 1];
      return { next: last.next, reward: last.reward };
    }

    function solveOptimalQ(gamma, slip, iterations) {
      let Q = createZeroQTable();
      const maxIter = iterations || 120;
      for (let k = 0; k < maxIter; k++) {
        const nextQ = createZeroQTable();
        let delta = 0;
        for (let s = 0; s < 25; s++) {
          if (!isAccessible(s) || isTerminal(s)) continue;
          for (let a = 0; a < 4; a++) {
            const dist = getTransitionDist(s, a, slip);
            let sum = 0;
            for (const t of dist) {
              const cont = isTerminal(t.next) ? 0 : Math.max(...Q[t.next]);
              sum += t.prob * (t.reward + gamma * cont);
            }
            nextQ[s][a] = sum;
            delta = Math.max(delta, Math.abs(sum - Q[s][a]));
          }
        }
        Q = nextQ;
        if (!iterations && delta < 1e-8) break;
      }
      return Q;
    }

    function getPolicyProbs(s, kind, optQ) {
      if (!isAccessible(s) || isTerminal(s)) return [0, 0, 0, 0];
      if (kind === `random`) return [0.25, 0.25, 0.25, 0.25];
      // 'optimal_soft': 80% on best action(s), 20% shared across all 4 (or deterministic-like soft)
      const qRow = optQ[s];
      const maxVal = Math.max(...qRow);
      const bestActs = [];
      for (let a = 0; a < 4; a++) {
        if (Math.abs(qRow[a] - maxVal) < 1e-6) bestActs.push(a);
      }
      const eps = 0.20;
      const probs = [eps / 4, eps / 4, eps / 4, eps / 4];
      for (const ba of bestActs) {
        probs[ba] += (1 - eps) / bestActs.length;
      }
      return probs;
    }

    function evaluatePolicy(gamma, slip, kind) {
      const optQ = solveOptimalQ(gamma, slip);
      let V = new Array(25).fill(0);
      for (let k = 0; k < 150; k++) {
        const nextV = new Array(25).fill(0);
        let delta = 0;
        for (let s = 0; s < 25; s++) {
          if (!isAccessible(s) || isTerminal(s)) continue;
          const pi = getPolicyProbs(s, kind, optQ);
          let vSum = 0;
          for (let a = 0; a < 4; a++) {
            const dist = getTransitionDist(s, a, slip);
            let qsa = 0;
            for (const t of dist) {
              const cont = isTerminal(t.next) ? 0 : V[t.next];
              qsa += t.prob * (t.reward + gamma * cont);
            }
            vSum += pi[a] * qsa;
          }
          nextV[s] = vSum;
          delta = Math.max(delta, Math.abs(vSum - V[s]));
        }
        V = nextV;
        if (delta < 1e-8) break;
      }
      const Q = createZeroQTable();
      for (let s = 0; s < 25; s++) {
        if (!isAccessible(s) || isTerminal(s)) continue;
        for (let a = 0; a < 4; a++) {
          const dist = getTransitionDist(s, a, slip);
          let qsa = 0;
          for (const t of dist) {
            const cont = isTerminal(t.next) ? 0 : V[t.next];
            qsa += t.prob * (t.reward + gamma * cont);
          }
          Q[s][a] = qsa;
        }
      }
      return { V, Q, optQ };
    }

    function bestActionOf(qRow) {
      const maxVal = Math.max(...qRow);
      const ties = [];
      for (let a = 0; a < 4; a++) {
        if (Math.abs(qRow[a] - maxVal) < 1e-9) ties.push(a);
      }
      return ties[Math.floor(Math.random() * ties.length)];
    }

    function deterministicBestAction(qRow) {
      let best = 0;
      for (let a = 1; a < 4; a++) {
        if (qRow[a] > qRow[best] + 1e-9) best = a;
      }
      return best;
    }

    function chooseEpsilonGreedy(s) {
      if (Math.random() < appState.epsilon) {
        return { a: Math.floor(Math.random() * 4), explored: true };
      }
      return { a: bestActionOf(appState.qlQ[s]), explored: false };
    }

    function performQLStep() {
      if (isTerminal(appState.qlAgentPos) || appState.qlStepsInEp >= 60) {
        appState.qlAgentPos = START;
        appState.qlEpisodeReturn = 0.0;
        appState.qlStepsInEp = 0;
      }
      const s = appState.qlAgentPos;
      const choice = chooseEpsilonGreedy(s);
      const a = choice.a;
      const trans = sampleTransition(s, a, appState.slipProb);
      const sNext = trans.next;
      const r = trans.reward;
      const terminalNext = isTerminal(sNext);
      const oldQ = appState.qlQ[s][a];
      const nextMax = terminalNext ? 0.0 : Math.max(...appState.qlQ[sNext]);
      const tdTarget = r + appState.gamma * nextMax;
      const tdError = tdTarget - oldQ;
      const newQ = oldQ + appState.alpha * tdError;

      appState.qlQ[s][a] = newQ;
      appState.qlVisitedPairs.add(`${s}:${a}`);
      appState.qlEpisodeReturn += Math.pow(appState.gamma, appState.qlStepsInEp) * r;
      appState.qlStepsInEp += 1;
      appState.qlAgentPos = sNext;
      appState.rlSampleCount += 1;
      appState.selectedState = s;

      appState.qlLastUpdate = {
        s, a, r, sNext, terminalNext, explored: choice.explored,
        oldQ, nextMax, tdTarget, tdError, newQ
      };

      if (terminalNext || appState.qlStepsInEp >= 60) {
        appState.qlEpisodes += 1;
        appState.qlReturns.push(appState.qlEpisodeReturn);
        if (appState.qlReturns.length > 150) appState.qlReturns.shift();
      }
    }

    function runOneQLEpisode() {
      if (isTerminal(appState.qlAgentPos) || appState.qlStepsInEp >= 60) {
        appState.qlAgentPos = START;
        appState.qlEpisodeReturn = 0.0;
        appState.qlStepsInEp = 0;
      }
      let guard = 0;
      while (guard < 60) {
        performQLStep();
        guard++;
        if (isTerminal(appState.qlAgentPos)) break;
      }
    }

    function trainQLEpisodes(count) {
      for (let i = 0; i < count; i++) {
        appState.qlAgentPos = START;
        appState.qlEpisodeReturn = 0.0;
        appState.qlStepsInEp = 0;
        runOneQLEpisode();
      }
      renderCurrentSlide();
    }

    function resetQL() {
      appState.qlQ = createZeroQTable();
      appState.qlEpisodes = 0;
      appState.qlReturns = [];
      appState.qlVisitedPairs = new Set();
      appState.qlLastUpdate = null;
      appState.qlAgentPos = START;
      appState.qlEpisodeReturn = 0.0;
      appState.qlStepsInEp = 0;
      appState.rlSampleCount = 0;
      renderCurrentSlide();
    }

    // =========================================================================
    // SLIDE DEFINITIONS (ALL 12 SLIDES WITH USER REFINEMENTS)
    // =========================================================================
    const SLIDES = [
      {
        id: 1,
        section: `MDP Foundations`,
        shortTitle: `The environment`,
        kicker: `Basics · 1 / 12`,
        title: `The environment: where the agent acts`,
        lead: `Reinforcement learning models sequential decision-making as a continuous loop between a decision-maker and an external world.`,
        bullets: [
          `<strong>Agent &amp; Environment:</strong> The <strong>agent</strong> chooses actions; the <strong>environment</strong> (everything outside the agent's direct control) responds with the next <strong>state</strong> and a scalar <strong>reward</strong>.`,
          `<strong>Consistent random-variable notation:</strong> We use uppercase letters (<span class="math-var">S<sub>t</sub></span>, <span class="math-var">A<sub>t</sub></span>, <span class="math-var">R<sub>t+1</sub></span>) for random variables at time step <span class="math-var">t</span>.`,
          `<strong>Realized values:</strong> We use lowercase letters (<span class="math-var">s</span>, <span class="math-var">a</span>, <span class="math-var">r</span>, <span class="math-var">s′</span>) for concrete outcomes observed in a specific step.`,
          `<strong>Grid World preview:</strong> On the right, the agent starts at <span class="math-mono">s20</span>, avoids walls and the <span class="math-mono">−1</span> trap (<span class="math-mono">s14</span>), and seeks the <span class="math-mono">+1</span> goal (<span class="math-mono">s4</span>).`
        ],
        formulaLabel: `Agent–Environment Interaction Interface`,
        formulaHtml: `
          (<span class="math-var">S<sub>t</sub></span>, <span class="math-var">A<sub>t</sub></span>)
          <span class="math-op">→</span>
          (<span class="math-var">R<sub>t+1</sub></span>, <span class="math-var">S<sub>t+1</sub></span>)
          <span style="margin-left:1.1rem; color:var(--on-surface-variant); font-size:0.95rem;">
            realized as (<span class="math-var">s</span>, <span class="math-var">a</span>) → (<span class="math-var">r</span>, <span class="math-var">s′</span>)
          </span>
        `,
        formulaLegend: `<strong>Capital vs. lowercase:</strong> <span class="math-var">S<sub>t</sub>, A<sub>t</sub>, R<sub>t+1</sub></span> denote random variables before an outcome occurs; <span class="math-var">s, a, r, s′</span> denote the realized state, action, reward, and next state.`
      },
      {
        id: 2,
        section: `MDP Foundations`,
        shortTitle: `Trial and reward`,
        kicker: `Basics · 2 / 12`,
        title: `How the agent learns: trial and reward`,
        lead: `Unlike supervised learning, no teacher labels the "right" action—the agent learns solely from scalar reward feedback.`,
        bullets: [
          `<strong>Joint environment response:</strong> After the agent picks <span class="math-var">A<sub>t</sub></span> in state <span class="math-var">S<sub>t</sub></span>, the environment jointly produces both <span class="math-var">R<sub>t+1</sub></span> and <span class="math-var">S<sub>t+1</sub></span>.`,
          `<strong>Where rewards come from:</strong> Rewards are generated by an <strong>external environment rule</strong> (e.g., market PnL or a <span class="math-mono">−0.04</span> step cost), never chosen or altered by the agent.`,
          `<strong>Trial-and-error credit assignment:</strong> Actions that lead to higher cumulative reward are reinforced over repeated interaction.`
        ],
        formulaLabel: `Interaction Trajectory Sequence`,
        formulaHtml: `
          <span class="math-var">S<sub>t</sub></span>
          <span class="math-op">→</span>
          <span class="math-var">A<sub>t</sub></span>
          <span class="math-op">→</span>
          (<span class="math-var">R<sub>t+1</sub></span>, <span class="math-var">S<sub>t+1</sub></span>)
          <span class="math-op">→</span>
          <span class="math-var">A<sub>t+1</sub></span>
          <span class="math-op">→</span>
          (<span class="math-var">R<sub>t+2</sub></span>, <span class="math-var">S<sub>t+2</sub></span>)
          <span class="math-op">→</span> ···
        `,
        formulaLegend: `Grouping <strong>(<span class="math-var">R<sub>t+1</sub>, S<sub>t+1</sub></span>)</strong> in parentheses emphasizes that the reward and the next state are emitted together by the environment after action <span class="math-var">A<sub>t</sub></span>.`
      },
      {
        id: 3,
        section: `MDP Foundations`,
        shortTitle: `Markov property`,
        kicker: `Basics · 3 / 12`,
        title: `States, actions and the Markov property`,
        lead: `A state summarizes everything relevant from the past so the agent can decide without memorizing the entire history.`,
        bullets: [
          `<strong>State space 𝓢:</strong> The 22 accessible cells (<span class="math-mono">s0</span>–<span class="math-mono">s24</span>, excluding walls <span class="math-mono">s7, s12, s17</span>); <span class="math-var">s</span> denotes a realized cell and <span class="math-var">S<sub>t</sub></span> the random state at time <span class="math-var">t</span>.`,
          `<strong>Action space 𝓐(<span class="math-var">s</span>):</strong> In each state <span class="math-var">s</span>, the agent selects an action <span class="math-var">a</span> ∈ {↑, →, ↓, ←}; invalid wall moves keep the agent in <span class="math-var">s</span>.`,
          `<strong>Markov property:</strong> Conditional on (<span class="math-var">S<sub>t</sub>, A<sub>t</sub></span>), the joint probability of (<span class="math-var">S<sub>t+1</sub>, R<sub>t+1</sub></span>) is independent of all earlier history.`,
          `<strong>Finance note:</strong> In asset management, raw prices alone are not Markov—states must pack recent returns, volatility, and current portfolio weights.`
        ],
        formulaLabel: `Markov Property (Joint State–Reward Dynamics)`,
        formulaHtml: `
          <span class="math-var">P</span>(<span class="math-var">S<sub>t+1</sub></span>, <span class="math-var">R<sub>t+1</sub></span> | <span class="math-var">S<sub>t</sub></span>, <span class="math-var">A<sub>t</sub></span>)
          <span class="math-op">=</span>
          <span class="math-var">P</span>(<span class="math-var">S<sub>t+1</sub></span>, <span class="math-var">R<sub>t+1</sub></span> | <span class="math-var">S</span><sub>0</sub>, <span class="math-var">A</span><sub>0</sub>, …, <span class="math-var">S<sub>t</sub></span>, <span class="math-var">A<sub>t</sub></span>)
        `,
        formulaLegend: `Both <span class="math-var">S<sub>t+1</sub></span> and <span class="math-var">R<sub>t+1</sub></span> are included: given the current state <span class="math-var">S<sub>t</sub></span> and action <span class="math-var">A<sub>t</sub></span>, earlier states and actions add zero predictive power.`
      },
      {
        id: 4,
        section: `MDP Foundations`,
        shortTitle: `Transitions & rewards`,
        kicker: `Basics · 4 / 12`,
        title: `Transitions and rewards: how the environment answers`,
        lead: `A finite Markov Decision Process is governed by its one-step transition-and-reward dynamics.`,
        bullets: [
          `<strong>One-step dynamics <span class="math-var">p</span>(<span class="math-var">s′, r | s, a</span>):</strong> Specifies the conditional probability of landing in state <span class="math-var">s′</span> and receiving reward <span class="math-var">r</span> after taking action <span class="math-var">a</span> in state <span class="math-var">s</span>.`,
          `<strong>Discrete reward outcomes:</strong> Every transition in this Grid World yields one of three external rewards: <span class="math-var">r</span> ∈ {+1, −1, −0.04}.`,
          `<strong>Deterministic vs. noisy transitions:</strong> With 0% slip, moves succeed reliably; with 20% lateral slip, the agent moves intended (80%) or slips sideways (10% left, 10% right).`,
          `<strong>Known vs. unknown model:</strong> A simulator or real market executes <span class="math-var">p</span>(<span class="math-var">s′, r | s, a</span>), but a model-free RL agent is not given this table.`
        ],
        formulaLabel: `MDP Dynamics & Possible Rewards`,
        formulaHtml: `
          <span class="math-var">p</span>(<span class="math-var">s′</span>, <span class="math-var">r</span> | <span class="math-var">s</span>, <span class="math-var">a</span>)
          <span class="math-op">=</span>
          <span class="math-var">P</span>(<span class="math-var">S<sub>t+1</sub></span>=<span class="math-var">s′</span>, <span class="math-var">R<sub>t+1</sub></span>=<span class="math-var">r</span> | <span class="math-var">S<sub>t</sub></span>=<span class="math-var">s</span>, <span class="math-var">A<sub>t</sub></span>=<span class="math-var">a</span>)
          <span style="margin-left:1rem; font-size:1rem;">
            with <span class="math-var">r</span> ∈ {+1, −1, −0.04}
          </span>
        `,
        formulaLegend: `<strong>Set notation:</strong> <span class="math-var">r</span> ∈ {+1, −1, −0.04} lists the three distinct reward outcomes (goal, loss, ordinary step). Click any cell and toggle slip on the right to inspect <span class="math-var">p</span>(<span class="math-var">s′, r | s, a</span>).`
      },
      {
        id: 5,
        section: `MDP Foundations`,
        shortTitle: `Return & discount`,
        kicker: `Basics · 5 / 12`,
        title: `Return and discount: rewards over time`,
        lead: `The agent's objective is not a single immediate reward, but the cumulative discounted return from time t onward.`,
        bullets: [
          `<strong>Return <span class="math-var">G<sub>t</sub></span>:</strong> Defined as <strong>the discounted sum of all future rewards</strong> received from step <span class="math-var">t + 1</span> onward.`,
          `<strong>Discount factor γ ∈ [0, 1):</strong> Scales future rewards by <span class="math-var">γ<sup>k</sup></span>, keeping infinite sums finite and encoding time preference.`,
          `<strong>Myopic vs. farsighted:</strong> As <span class="math-var">γ</span> → 0, the agent cares only about immediate feedback; as <span class="math-var">γ</span> → 1, long-horizon compounding dominates.`,
          `<strong>Grid World example:</strong> Reaching the <span class="math-mono">+1</span> goal in 8 moves (<span class="math-var">R<sub>t+8</sub></span> = +1) discounts the goal reward by <span class="math-var">γ</span><sup>7</sup> = 0.92<sup>7</sup> ≈ 0.558.`
        ],
        formulaLabel: `Discounted Return`,
        formulaHtml: `
          <span class="math-var">G<sub>t</sub></span>
          <span class="math-op">=</span>
          <span class="math-var">R<sub>t+1</sub></span> + <span class="math-var">γ R<sub>t+2</sub></span> + <span class="math-var">γ</span><sup>2</sup><span class="math-var">R<sub>t+3</sub></span> + ···
          <span class="math-op">=</span>
          ∑<sub><span class="math-var">k</span>=0</sub><sup>∞</sup> <span class="math-var">γ<sup>k</sup> R<sub>t+k+1</sub></span>
        `,
        formulaLegend: `Move the <strong>γ</strong> slider on the right to see how discounting reshapes the total return <span class="math-var">G</span><sub>0</sub> along the 8-step path from <span class="math-mono">s20</span> to <span class="math-mono">s4</span>.`
      },
      {
        id: 6,
        section: `MDP Foundations`,
        shortTitle: `Policy π`,
        kicker: `Basics · 6 / 12`,
        title: `Policy: the agent's rule of behaviour`,
        lead: `A policy is the decision rule mapping observed states to actions—the portfolio strategy the agent executes.`,
        bullets: [
          `<strong>Stochastic policy:</strong> Assigns a probability distribution over actions given the current state, <span class="math-var">π</span>(<span class="math-var">a</span> | <span class="math-var">s</span>) = <span class="math-var">P</span>(<span class="math-var">A<sub>t</sub></span> = <span class="math-var">a</span> | <span class="math-var">S<sub>t</sub></span> = <span class="math-var">s</span>).`,
          `<strong>Deterministic policy:</strong> A special case that maps each state directly to one chosen action, <span class="math-var">π</span>(<span class="math-var">s</span>) = <span class="math-var">a</span> (equivalent to placing probability 1 on action <span class="math-var">a</span>).`,
          `<strong>Why keep them notationally distinct:</strong> Separating <span class="math-var">π</span>(<span class="math-var">a</span> | <span class="math-var">s</span>) from <span class="math-var">π</span>(<span class="math-var">s</span>) avoids ambiguity between probabilities and chosen actions.`
        ],
        formulaLabel: `Stochastic vs. Deterministic Policy`,
        formulaHtml: `
          <div>Stochastic: &nbsp;<span class="math-var">π</span>(<span class="math-var">a</span> | <span class="math-var">s</span>) <span class="math-op">=</span> <span class="math-var">P</span>(<span class="math-var">A<sub>t</sub></span> = <span class="math-var">a</span> | <span class="math-var">S<sub>t</sub></span> = <span class="math-var">s</span>), &nbsp; ∑<sub><span class="math-var">a</span></sub> <span class="math-var">π</span>(<span class="math-var">a</span> | <span class="math-var">s</span>) = 1</div>
          <div style="margin-top:0.35rem;">Deterministic: &nbsp;<span class="math-var">π</span>(<span class="math-var">s</span>) <span class="math-op">=</span> <span class="math-var">a</span> &nbsp;<span style="font-size:0.92rem; color:var(--on-surface-variant);">(probability 1 on a single action)</span></div>
        `,
        formulaLegend: `Toggle between <strong>Deterministic</strong> and <strong>Stochastic</strong> on the Grid World to compare single-arrow rules against probability distributions over {↑, →, ↓, ←}.`
      },
      {
        id: 7,
        section: `Values & Bellman`,
        shortTitle: `Value functions`,
        kicker: `Basics · 7 / 12`,
        title: `Value functions: how good is a state or an action?`,
        lead: `Value functions evaluate how much discounted return an agent can expect when following a specified policy π.`,
        bullets: [
          `<strong>State-value function <span class="math-var">V<sup>π</sup></span>(<span class="math-var">s</span>):</strong> The expected return starting in state <span class="math-var">s</span> and following policy <span class="math-var">π</span> thereafter.`,
          `<strong>Action-value function <span class="math-var">Q<sup>π</sup></span>(<span class="math-var">s, a</span>):</strong> The expected return starting in state <span class="math-var">s</span>, taking action <span class="math-var">a</span> at step <span class="math-var">t</span>, and following <span class="math-var">π</span> from step <span class="math-var">t + 1</span> onward.`,
          `<strong>Why <span class="math-var">Q<sup>π</sup></span> matters for control:</strong> Fixing the first action <span class="math-var">a</span> lets an algorithm ask: <em>“What happens if I try action <span class="math-var">a</span> right now, then return to <span class="math-var">π</span>?”</em>`,
          `<strong>Policy-indexed consistency:</strong> Every value function carries the superscript <span class="math-var">π</span> because values depend on the strategy being followed.`
        ],
        formulaLabel: `State-Value and Action-Value Functions under Policy π`,
        formulaHtml: `
          <div><span class="math-var">V<sup>π</sup></span>(<span class="math-var">s</span>) <span class="math-op">=</span> 𝔼<sub><span class="math-var">π</span></sub>[<span class="math-var">G<sub>t</sub></span> | <span class="math-var">S<sub>t</sub></span> = <span class="math-var">s</span>]</div>
          <div style="margin-top:0.35rem;"><span class="math-var">Q<sup>π</sup></span>(<span class="math-var">s, a</span>) <span class="math-op">=</span> 𝔼<sub><span class="math-var">π</span></sub>[<span class="math-var">G<sub>t</sub></span> | <span class="math-var">S<sub>t</sub></span> = <span class="math-var">s</span>, <span class="math-var">A<sub>t</sub></span> = <span class="math-var">a</span>]</div>
        `,
        formulaLegend: `Switch between <strong>V<sup>π</sup>(s)</strong> and <strong>Q<sup>π</sup>(s, a)</strong> on the right, and compare a <strong>Uniform Random</strong> policy against a <strong>Near-Optimal ε-soft</strong> policy.`
      },
      {
        id: 8,
        section: `Values & Bellman`,
        shortTitle: `Bellman expectation`,
        kicker: `Basics · 8 / 12`,
        title: `The Bellman expectation equation`,
        lead: `The Bellman expectation equation links the value of a state today recursively to the values of its immediate successor states.`,
        bullets: [
          `<strong>One-step decomposition:</strong> Split <span class="math-var">G<sub>t</sub></span> into the immediate reward <span class="math-var">R<sub>t+1</sub></span> plus the discounted future return <span class="math-var">γ G<sub>t+1</sub></span>.`,
          `<strong>Apply the Markov property:</strong> Given <span class="math-var">S<sub>t+1</sub> = s′</span>, the expected future return collapses cleanly into <span class="math-var">V<sup>π</sup></span>(<span class="math-var">s′</span>).`,
          `<strong>Two-layer expectation:</strong> First average over actions chosen by the agent's policy <span class="math-var">π</span>(<span class="math-var">a</span> | <span class="math-var">s</span>), then over next outcomes <span class="math-var">p</span>(<span class="math-var">s′, r | s, a</span>).`,
          `<strong>Policy evaluation:</strong> For a fixed policy <span class="math-var">π</span>, this gives a linear system whose unique solution is <span class="math-var">V<sup>π</sup></span>.`
        ],
        formulaLabel: `Bellman Expectation Equation for V^π(s)`,
        formulaHtml: `
          <div><span class="math-var">V<sup>π</sup></span>(<span class="math-var">s</span>) <span class="math-op">=</span> 𝔼<sub><span class="math-var">π</span></sub>[<span class="math-var">R<sub>t+1</sub></span> + <span class="math-var">γ V<sup>π</sup></span>(<span class="math-var">S<sub>t+1</sub></span>) | <span class="math-var">S<sub>t</sub></span> = <span class="math-var">s</span>]</div>
          <div style="margin-top:0.35rem;"><span class="math-var">V<sup>π</sup></span>(<span class="math-var">s</span>) <span class="math-op">=</span> ∑<sub><span class="math-var">a</span></sub> <span class="math-var">π</span>(<span class="math-var">a</span> | <span class="math-var">s</span>) ∑<sub><span class="math-var">s′, r</span></sub> <span class="math-var">p</span>(<span class="math-var">s′, r</span> | <span class="math-var">s, a</span>) [<span class="math-var">r</span> + <span class="math-var">γ V<sup>π</sup></span>(<span class="math-var">s′</span>)]</div>
        `,
        formulaLegend: `Click any accessible cell <span class="math-var">s</span> on the Grid World to inspect the exact one-step Bellman expectation backup over <span class="math-var">π</span>(<span class="math-var">a</span> | <span class="math-var">s</span>) and <span class="math-var">p</span>(<span class="math-var">s′, r | s, a</span>).`
      },
      {
        id: 9,
        section: `Values & Bellman`,
        shortTitle: `Bellman optimality`,
        kicker: `Basics · 9 / 12`,
        title: `The Bellman optimality equation`,
        lead: `To find the best possible strategy π*, replace the policy average with maximization over the best continuation action.`,
        bullets: [
          `<strong>Optimal action-value <span class="math-var">Q*</span>(<span class="math-var">s, a</span>):</strong> Maximum expected return achievable by taking <span class="math-var">a</span> in <span class="math-var">s</span> and acting optimally thereafter.`,
          `<strong>Optimal state-value &amp; policy:</strong> <span class="math-var">V*</span>(<span class="math-var">s</span>) = max<sub><span class="math-var">a</span></sub> <span class="math-var">Q*</span>(<span class="math-var">s, a</span>), and an optimal greedy policy picks <span class="math-var">π*</span>(<span class="math-var">s</span>) ∈ arg max<sub><span class="math-var">a</span></sub> <span class="math-var">Q*</span>(<span class="math-var">s, a</span>).`,
          `<strong>Value iteration:</strong> Repeatedly apply the optimality backup across all states until <span class="math-var">Q<sub>k</sub></span> converges to <span class="math-var">Q*</span>.`,
          `<strong>Why local greediness works:</strong> Because <span class="math-var">Q*</span> already caches optimal future returns, a one-step arg max is globally optimal.`
        ],
        formulaLabel: `Bellman Optimality Equation for Q*(s, a)`,
        formulaHtml: `
          <span class="math-var">Q*</span>(<span class="math-var">s, a</span>)
          <span class="math-op">=</span>
          ∑<sub><span class="math-var">s′, r</span></sub> <span class="math-var">p</span>(<span class="math-var">s′, r</span> | <span class="math-var">s, a</span>)
          [<span class="math-var">r</span> + <span class="math-var">γ</span> max<sub><span class="math-var">a′</span></sub> <span class="math-var">Q*</span>(<span class="math-var">s′, a′</span>)]
        `,
        formulaLegend: `Use <strong>Step Value Iteration</strong> or <strong>Converge Q*</strong> on the right to watch optimality backups propagate backward from the <span class="math-mono">+1</span> goal and <span class="math-mono">−1</span> trap.`
      },
      {
        id: 10,
        section: `DP vs. RL`,
        shortTitle: `DP vs. RL`,
        kicker: `Basics · 10 / 12`,
        title: `Dynamic Programming vs. Reinforcement Learning`,
        lead: `Exact Bellman planning and model-free RL pursue the same optimal values, but under fundamentally different assumptions.`,
        bullets: [
          `<strong>Model requirement:</strong> Dynamic Programming is <strong>model-based</strong> (needs exact <span class="math-var">p</span>(<span class="math-var">s′, r | s, a</span>)); Reinforcement Learning is <strong>model-free</strong> and learns from experienced samples (<span class="math-var">s, a, r, s′</span>).`,
          `<strong>Full-width vs. sample backups:</strong> DP averages over every theoretical branch; RL updates using the single transition actually observed.`,
          `<strong>Curse of dimensionality:</strong> Exhaustive DP sweeps over all states in 𝓢 become intractable in multi-asset finance; RL learns <strong>online</strong> along visited trajectories.`
        ],
        formulaLabel: `Full-Width Planning Backup vs. Sample-Based RL Backup`,
        formulaHtml: `
          <div>DP: &nbsp;<span class="math-var">Q<sub>k+1</sub></span>(<span class="math-var">s,a</span>) <span class="math-op">=</span> ∑<sub><span class="math-var">s′,r</span></sub> <span class="math-var">p</span>(<span class="math-var">s′,r</span>|<span class="math-var">s,a</span>) [<span class="math-var">r</span> + <span class="math-var">γ</span> max<sub><span class="math-var">a′</span></sub> <span class="math-var">Q<sub>k</sub></span>(<span class="math-var">s′,a′</span>)]</div>
          <div style="margin-top:0.35rem;">RL: &nbsp;<span class="math-var">Q</span>(<span class="math-var">s,a</span>) <span class="math-op">←</span> <span class="math-var">Q</span>(<span class="math-var">s,a</span>) + <span class="math-var">α</span> [<span class="math-var">r</span> + <span class="math-var">γ</span> max<sub><span class="math-var">a′</span></sub> <span class="math-var">Q</span>(<span class="math-var">s′,a′</span>) − <span class="math-var">Q</span>(<span class="math-var">s,a</span>)]</div>
        `,
        formulaLegend: `Compare one exhaustive <strong>DP Sweep</strong> (evaluating all 80 non-terminal state–action pairs across 𝓢) against one <strong>RL Sample</strong> (updating a single observed pair) on the Grid World.`,
        extraCompare: true
      },
      {
        id: 11,
        section: `Q-Learning`,
        shortTitle: `Q-learning step`,
        kicker: `Basics · 11 / 12`,
        title: `Q-learning: learn from one observed step`,
        lead: `Q-learning turns each observed transition (s, a, r, s′) into a temporal-difference (TD) update without knowing p(s′, r | s, a).`,
        bullets: [
          `<strong>TD target:</strong> Combines the observed reward <span class="math-var">r</span> with the discounted best continuation estimate <span class="math-var">γ</span> max<sub><span class="math-var">a′</span></sub> <span class="math-var">Q</span>(<span class="math-var">s′, a′</span>).`,
          `<strong>Terminal-state boundary:</strong> When <span class="math-var">s′</span> is a terminal state (<span class="math-mono">+1</span> goal or <span class="math-mono">−1</span> loss), there are no future steps—so max<sub><span class="math-var">a′</span></sub> <span class="math-var">Q</span>(<span class="math-var">s′, a′</span>) = 0.`,
          `<strong>TD error δ:</strong> Measures target minus current estimate <span class="math-var">Q</span>(<span class="math-var">s, a</span>), nudging <span class="math-var">Q</span>(<span class="math-var">s, a</span>) toward the target with step size <span class="math-var">α</span>.`
        ],
        formulaLabel: `Tabular Q-Learning Update Rule`,
        formulaHtml: `
          <span class="math-var">Q</span>(<span class="math-var">s, a</span>)
          <span class="math-op">←</span>
          <span class="math-var">Q</span>(<span class="math-var">s, a</span>) + <span class="math-var">α</span>
          [<span class="math-var">r</span> + <span class="math-var">γ</span> max<sub><span class="math-var">a′</span></sub> <span class="math-var">Q</span>(<span class="math-var">s′, a′</span>) − <span class="math-var">Q</span>(<span class="math-var">s, a</span>)]
        `,
        formulaLegend: `<strong>Legend:</strong> <span class="math-var">r</span> + <span class="math-var">γ</span> max<sub><span class="math-var">a′</span></sub> <span class="math-var">Q</span>(<span class="math-var">s′, a′</span>) is the <strong>TD target</strong> (with max<sub><span class="math-var">a′</span></sub> <span class="math-var">Q</span>(<span class="math-var">s′, a′</span>) = 0 if <span class="math-var">s′</span> is terminal); target − <span class="math-var">Q</span>(<span class="math-var">s, a</span>) is the <strong>TD error δ</strong>.`
      },
      {
        id: 12,
        section: `Q-Learning`,
        shortTitle: `Exploration & α, γ, ε`,
        kicker: `Basics · 12 / 12`,
        title: `Exploration and the settings α, γ, ε`,
        lead: `Effective learning balances exploring uncertain actions with exploiting known rewards—while separating algorithm tuning from the problem objective.`,
        bullets: [
          `<strong>ε-greedy exploration:</strong> At each step, choose a random action with probability <span class="math-var">ε</span>, or a greedy action arg max<sub><span class="math-var">a</span></sub> <span class="math-var">Q</span>(<span class="math-var">S<sub>t</sub>, a</span>) with probability 1 − <span class="math-var">ε</span>.`,
          `<strong>Algorithm hyperparameters (α, ε):</strong> Learning rate <span class="math-var">α</span> controls update speed; <span class="math-var">ε</span> controls exploration during training.`,
          `<strong>Problem discount factor (γ):</strong> Unlike <span class="math-var">α</span> and <span class="math-var">ε</span>, <span class="math-var">γ</span> defines the <strong>decision objective itself</strong> (how valuable future returns are)—changing <span class="math-var">γ</span> changes the optimal policy <span class="math-var">π*</span>.`
        ],
        formulaLabel: `ε-Greedy Action Selection Rule`,
        formulaHtml: `
          <span class="math-var">A<sub>t</sub></span> <span class="math-op">=</span>
          <span class="math-cases">
            <span>random action uniformly from 𝓐(<span class="math-var">S<sub>t</sub></span>)</span>
            <span class="math-case-cond">with probability <span class="math-var">ε</span></span>
            <span>arg max<sub><span class="math-var">a</span></sub> <span class="math-var">Q</span>(<span class="math-var">S<sub>t</sub></span>, <span class="math-var">a</span>)</span>
            <span class="math-case-cond">with probability 1 − <span class="math-var">ε</span></span>
          </span>
        `,
        formulaLegend: `Tune <strong>α, ε</strong> (algorithm hyperparameters) and <strong>γ</strong> (problem objective) on the right, then train 100 episodes to watch episode returns converge.`,
        extraParams: true
      }
    ];

    // =========================================================================
    // NAVIGATION & RENDERING
    // =========================================================================
    function goToSlide(idx) {
      const clamped = Math.max(0, Math.min(SLIDES.length - 1, idx));
      appState.slideIndex = clamped;
      renderCurrentSlide();
    }

    function prevSlide() {
      goToSlide(appState.slideIndex - 1);
    }

    function nextSlide() {
      goToSlide(appState.slideIndex + 1);
    }

    function renderDotNav() {
      const nav = document.getElementById(`dot-nav`);
      if (!nav) return;
      nav.innerHTML = SLIDES.map((s, idx) => {
        const active = idx === appState.slideIndex ? `active` : ``;
        const currAttr = idx === appState.slideIndex ? `aria-current="step"` : ``;
        return `<button type="button" class="dot-btn ${active}" ${currAttr} data-tooltip="${s.id}. ${s.shortTitle}" aria-label="Go to slide ${s.id}: ${s.shortTitle}" onclick="goToSlide(${idx})"></button>`;
      }).join(``);
    }

    function renderLeftColumn(slide) {
      const container = document.getElementById(`slide-theory`);
      if (!container) return;

      let extraHtml = ``;
      if (slide.extraCompare) {
        extraHtml = `
          <div class="compare-grid">
            <div class="compare-card">
              <h3>Dynamic Programming</h3>
              <ul>
                <li>Requires known model <em>p</em>(<em>s′, r</em> | <em>s, a</em>)</li>
                <li>Full-width expectation backups</li>
                <li>Exhaustive sweeps over all states 𝓢</li>
                <li>Suffers curse of dimensionality</li>
              </ul>
            </div>
            <div class="compare-card highlight">
              <h3>Reinforcement Learning</h3>
              <ul>
                <li>Model-free: no transition table needed</li>
                <li>Sample backups from (<em>s, a, r, s′</em>)</li>
                <li>Online learning on visited states</li>
                <li>Scales to high-dimensional portfolios</li>
              </ul>
            </div>
          </div>
        `;
      } else if (slide.extraParams) {
        extraHtml = `
          <div class="compare-grid">
            <div class="compare-card highlight">
              <h3>Algorithm Hyperparameters (α, ε)</h3>
              <ul>
                <li><strong>α</strong>: step size toward TD target</li>
                <li><strong>ε</strong>: explore vs. exploit probability</li>
                <li>Shape <em>how fast</em> we learn <span class="math-var">Q*</span></li>
              </ul>
            </div>
            <div class="compare-card">
              <h3>Problem Definition (γ)</h3>
              <ul>
                <li><strong>γ</strong>: discount factor in <span class="math-var">G<sub>t</sub></span></li>
                <li>Part of the reward objective</li>
                <li>Changing <span class="math-var">γ</span> alters <span class="math-var">π*</span> itself</li>
              </ul>
            </div>
          </div>
        `;
      }

      container.innerHTML = `
        <p class="slide-kicker">${slide.kicker}</p>
        <h2 class="slide-title">${slide.title}</h2>
        <p class="slide-lead">${slide.lead}</p>
        <ul class="bullet-list">
          ${slide.bullets.map(b => `<li>${b}</li>`).join(``)}
        </ul>
        <div class="formula-box">
          <div class="formula-label">
            <span>${slide.formulaLabel}</span>
            <span class="chip">Key Formula</span>
          </div>
          <div class="formula-expr">${slide.formulaHtml}</div>
          <p class="formula-legend">${slide.formulaLegend}</p>
        </div>
        ${extraHtml}
      `;
    }

    function heatClassForValue(val) {
      if (val > 0.55) return `heat-p3`;
      if (val > 0.25) return `heat-p2`;
      if (val > 0.02) return `heat-p1`;
      if (val < -0.45) return `heat-n2`;
      if (val < -0.05) return `heat-n1`;
      return ``;
    }

    function buildGridHtml(options) {
      const cells = [];
      for (let s = 0; s < 25; s++) {
        const isWall = WALLS.has(s);
        const isGoal = s === GOAL;
        const isLoss = s === LOSS;
        const isStart = s === START;
        const classes = [`cell`];

        if (isWall) classes.push(`wall`);
        else if (isGoal) classes.push(`goal`);
        else if (isLoss) classes.push(`loss`);
        else if (isStart) classes.push(`start`);

        if (!isWall && !isGoal && !isLoss && options.heatFn) {
          const hCls = options.heatFn(s);
          if (hCls) classes.push(hCls);
        }
        if (options.selectedState === s && !isWall) classes.push(`selected-cell`);
        if (options.pathSet && options.pathSet.has(s)) classes.push(`path-cell`);
        if (options.slipMap && options.slipMap.has(s)) {
          const role = options.slipMap.get(s);
          classes.push(role === `intended` ? `slip-intended` : `slip-side`);
        }

        const showId = options.showIds !== false;
        const idHtml = showId ? `<span class="cell-id">${stateName(s)}</span>` : ``;
        let tagHtml = ``;
        if (isGoal) tagHtml = `<span class="cell-tag">Goal</span>`;
        else if (isLoss) tagHtml = `<span class="cell-tag">Loss</span>`;
        else if (isStart) tagHtml = `<span class="cell-tag">Start</span>`;

        let inner = ``;
        if (isWall) {
          inner = `<span class="cell-center">Wall</span>`;
        } else if (isGoal) {
          inner = options.agentPos === s ? `<span class="agent-dot">A</span>` : `<span class="cell-center">+1</span>`;
        } else if (isLoss) {
          inner = options.agentPos === s ? `<span class="agent-dot">A</span>` : `<span class="cell-center">−1</span>`;
        } else if (options.agentPos === s) {
          inner = `<span class="agent-dot">A</span>`;
        } else if (options.cellRenderer) {
          inner = options.cellRenderer(s);
        }

        const aria = isWall ? `Wall ${stateName(s)}` : `State ${stateName(s)}`;
        const clickAttr = isWall ? `disabled aria-disabled="true"` : `onclick="handleGridCellClick(${s})"`;
        cells.push(`<button type="button" class="${classes.join(` `)}" ${clickAttr} aria-label="${aria}">${idHtml}${inner}${tagHtml}</button>`);
      }
      return `<div class="grid-board">${cells.join(``)}</div>`;
    }

    function gridLegendHtml(extraItems) {
      const items = [
        `<span class="legend-item"><i class="swatch agent"></i> Agent</span>`,
        `<span class="legend-item"><i class="swatch start"></i> Start (s20)</span>`,
        `<span class="legend-item"><i class="swatch goal"></i> Goal +1 (s4)</span>`,
        `<span class="legend-item"><i class="swatch loss"></i> Loss −1 (s14)</span>`,
        `<span class="legend-item"><i class="swatch wall"></i> Wall</span>`
      ];
      if (extraItems) items.push(...extraItems);
      return `<div class="grid-legend">${items.join(``)}</div>`;
    }

    // =========================================================================
    // INTERACTION HANDLERS (ALL HOISTED FUNCTION DECLARATIONS)
    // =========================================================================
    function handleGridCellClick(s) {
      if (!isAccessible(s)) return;
      appState.selectedState = s;
      const slideNum = appState.slideIndex + 1;
      if (slideNum === 1 || slideNum === 2) {
        // If clicked adjacent to agentPos, move there
        const r1 = Math.floor(appState.agentPos / COLS);
        const c1 = appState.agentPos % COLS;
        const r2 = Math.floor(s / COLS);
        const c2 = s % COLS;
        const dr = r2 - r1;
        const dc = c2 - c1;
        const match = ACTIONS.find(a => a.dr === dr && a.dc === dc);
        if (match) {
          moveManualAgent(match.id);
          return;
        }
      }
      renderRightColumn(SLIDES[appState.slideIndex]);
    }

    function moveManualAgent(dirId) {
      if (isTerminal(appState.agentPos)) {
        resetManualAgent();
      }
      const s = appState.agentPos;
      const res = sampleTransition(s, dirId, appState.slideIndex === 3 ? appState.slipProb : 0);
      appState.agentPos = res.next;
      appState.selectedState = res.next;
      const stepIdx = appState.trajectory.length - 1;
      appState.episodeReturn += Math.pow(appState.gamma, stepIdx) * res.reward;
      appState.lastStep = { s, a: dirId, r: res.reward, sNext: res.next };
      appState.trajectory.push({ s: res.next, a: dirId, r: res.reward });
      renderRightColumn(SLIDES[appState.slideIndex]);
    }

    function resetManualAgent() {
      appState.agentPos = START;
      appState.selectedState = START;
      appState.trajectory = [{ s: START, a: null, r: null }];
      appState.episodeReturn = 0.0;
      appState.lastStep = null;
      renderRightColumn(SLIDES[appState.slideIndex]);
    }

    function setSlideSlip(val) {
      appState.slipProb = parseFloat(val);
      renderRightColumn(SLIDES[appState.slideIndex]);
    }

    function setSelectedAction(a) {
      appState.selectedAction = a;
      renderRightColumn(SLIDES[appState.slideIndex]);
    }

    function setGammaFromSlider(val) {
      appState.gamma = parseFloat(val);
      renderRightColumn(SLIDES[appState.slideIndex]);
    }

    function setAlphaFromSlider(val) {
      appState.alpha = parseFloat(val);
      renderRightColumn(SLIDES[appState.slideIndex]);
    }

    function setEpsilonFromSlider(val) {
      appState.epsilon = parseFloat(val);
      renderRightColumn(SLIDES[appState.slideIndex]);
    }

    function setPolicyMode(mode) {
      appState.policyMode = mode;
      renderRightColumn(SLIDES[appState.slideIndex]);
    }

    function setValueMode(mode) {
      appState.valueMode = mode;
      renderRightColumn(SLIDES[appState.slideIndex]);
    }

    function setEvalPolicyKind(kind) {
      appState.evalPolicyKind = kind;
      renderRightColumn(SLIDES[appState.slideIndex]);
    }

    function stepValueIteration() {
      const nextQ = createZeroQTable();
      for (let s = 0; s < 25; s++) {
        if (!isAccessible(s) || isTerminal(s)) continue;
        for (let a = 0; a < 4; a++) {
          const dist = getTransitionDist(s, a, appState.slipProb);
          let sum = 0;
          for (const t of dist) {
            const cont = isTerminal(t.next) ? 0 : Math.max(...appState.viQ[t.next]);
            sum += t.prob * (t.reward + appState.gamma * cont);
          }
          nextQ[s][a] = sum;
        }
      }
      appState.viQ = nextQ;
      appState.viK += 1;
      appState.dpSweeps += 1;
      renderRightColumn(SLIDES[appState.slideIndex]);
    }

    function convergeValueIteration() {
      appState.viQ = solveOptimalQ(appState.gamma, appState.slipProb);
      appState.viK = 40;
      appState.dpSweeps += 1;
      renderRightColumn(SLIDES[appState.slideIndex]);
    }

    function resetValueIteration() {
      appState.viQ = createZeroQTable();
      appState.viK = 0;
      renderRightColumn(SLIDES[appState.slideIndex]);
    }

    function setDpVsRlMode(mode) {
      appState.dpVsRlMode = mode;
      renderRightColumn(SLIDES[appState.slideIndex]);
    }

    function triggerSingleRLSample() {
      performQLStep();
      renderRightColumn(SLIDES[appState.slideIndex]);
    }

    function triggerSingleDPSweep() {
      stepValueIteration();
    }

    function triggerRunQLEpisode() {
      runOneQLEpisode();
      renderRightColumn(SLIDES[appState.slideIndex]);
    }

    // =========================================================================
    // RIGHT COLUMN RENDERER PER SLIDE
    // =========================================================================
    function renderRightColumn(slide) {
      const panel = document.getElementById(`grid-panel`);
      if (!panel) return;
      const n = slide.id;

      // SLIDE 1 & SLIDE 2: Manual / Step-by-step Agent-Environment Loop
      if (n === 1 || n === 2) {
        const pathSet = new Set(appState.trajectory.map(t => t.s));
        const gridHtml = buildGridHtml({
          agentPos: appState.agentPos,
          pathSet: n === 2 ? pathSet : null
        });
        const ls = appState.lastStep;
        const readoutHtml = ls
          ? `<div class="readout-grid">
               <div class="readout-cell"><small>State s</small><strong>${stateName(ls.s)}</strong></div>
               <div class="readout-cell"><small>Action a</small><strong>${ACTIONS[ls.a].arrow} ${ACTIONS[ls.a].label}</strong></div>
               <div class="readout-cell"><small>Reward r</small><strong>${ls.r >= 0 ? `+` : ``}${ls.r.toFixed(2)}</strong></div>
               <div class="readout-cell"><small>Next s′</small><strong>${stateName(ls.sNext)}</strong></div>
             </div>`
          : `<div class="readout-grid">
               <div class="readout-cell"><small>Current S<sub>t</sub></small><strong>${stateName(appState.agentPos)}</strong></div>
               <div class="readout-cell"><small>Steps</small><strong>${appState.trajectory.length - 1}</strong></div>
               <div class="readout-cell"><small>Step rule</small><strong>−0.04 / +1 / −1</strong></div>
               <div class="readout-cell"><small>Return G<sub>0</sub></small><strong>${appState.episodeReturn.toFixed(2)}</strong></div>
             </div>`;

        const trajStr = appState.trajectory.slice(-4).map((item, idx, arr) => {
          if (item.a === null) return stateName(item.s);
          return `→ ${ACTIONS[item.a].arrow} → (${item.r >= 0 ? `+` : ``}${item.r.toFixed(2)}, ${stateName(item.s)})`;
        }).join(` `);

        panel.innerHTML = `
          <div class="grid-panel-head">
            <div>
              <p class="grid-panel-kicker">Interactive 5×5 Grid World</p>
              <h3 class="grid-panel-title">${n === 1 ? `Move the agent to observe (S<sub>t</sub>, A<sub>t</sub>) → (R<sub>t+1</sub>, S<sub>t+1</sub>)` : `Build a trajectory from external reward rules`}</h3>
            </div>
            <span class="chip info">${isTerminal(appState.agentPos) ? `Terminal reached` : `Active at ${stateName(appState.agentPos)}`}</span>
          </div>
          <div class="grid-board-wrap">
            ${gridHtml}
            ${gridLegendHtml()}
          </div>
          <div class="dpad-row">
            <div class="dpad" role="group" aria-label="Move agent">
              <button type="button" class="btn" onclick="moveManualAgent(0)" aria-label="Move Up">↑</button>
              <button type="button" class="btn" onclick="moveManualAgent(1)" aria-label="Move Right">→</button>
              <button type="button" class="btn" onclick="moveManualAgent(2)" aria-label="Move Down">↓</button>
              <button type="button" class="btn" onclick="moveManualAgent(3)" aria-label="Move Left">←</button>
            </div>
            <button type="button" class="btn" onclick="resetManualAgent()">Reset to s20</button>
          </div>
          <div class="readout-box">
            ${readoutHtml}
            ${n === 2 ? `<div style="font-family:var(--font-mono); font-size:0.78rem; color:var(--on-surface-variant); border-top:1px solid var(--outline-variant); padding-top:0.35rem;">Recent: ${trajStr}</div>` : ``}
          </div>
        `;
        return;
      }

      // SLIDE 3: States, Actions and the Markov Property
      if (n === 3) {
        const s = isAccessible(appState.selectedState) ? appState.selectedState : START;
        const validNeighbors = new Set();
        for (let a = 0; a < 4; a++) {
          validNeighbors.add(stepDeterministic(s, a).next);
        }
        const gridHtml = buildGridHtml({
          selectedState: s,
          pathSet: validNeighbors,
          cellRenderer: (cellIdx) => `<span class="cell-center" style="font-size:0.75rem; color:var(--on-surface-variant);">${validNeighbors.has(cellIdx) ? `reach` : ``}</span>`
        });
        panel.innerHTML = `
          <div class="grid-panel-head">
            <div>
              <p class="grid-panel-kicker">Interactive 5×5 Grid World</p>
              <h3 class="grid-panel-title">State Space 𝓢 (22 accessible cells)</h3>
            </div>
            <span class="chip info">Selected: ${stateName(s)}</span>
          </div>
          <div class="grid-board-wrap">
            ${gridHtml}
            ${gridLegendHtml()}
          </div>
          <div class="readout-box">
            <div class="readout-grid">
              <div class="readout-cell"><small>State s</small><strong>${stateName(s)}</strong></div>
              <div class="readout-cell"><small>Row, Col</small><strong>(${Math.floor(s / 5)}, ${s % 5})</strong></div>
              <div class="readout-cell"><small>Actions 𝓐(s)</small><strong>{↑, →, ↓, ←}</strong></div>
              <div class="readout-cell"><small>Markov?</small><strong>Yes (cell suffices)</strong></div>
            </div>
            <div style="font-size:0.84rem; color:var(--on-surface-variant); border-top:1px solid var(--outline-variant); padding-top:0.35rem;">
              Click any cell: knowing <strong>${stateName(s)}</strong> and action <strong>a</strong> completely determines the transition distribution to outlined reachable cells, independent of how you arrived at ${stateName(s)}.
            </div>
          </div>
        `;
        return;
      }

      // SLIDE 4: Transitions and Rewards
      if (n === 4) {
        const s = isAccessible(appState.selectedState) && !isTerminal(appState.selectedState) ? appState.selectedState : 15;
        const a = appState.selectedAction;
        const dist = getTransitionDist(s, a, appState.slipProb);
        const slipMap = new Map();
        for (const item of dist) {
          slipMap.set(item.next, item.role);
        }
        const probLabelMap = new Map();
        for (const item of dist) {
          probLabelMap.set(item.next, `${Math.round(item.prob * 100)}%`);
        }

        const gridHtml = buildGridHtml({
          selectedState: s,
          slipMap,
          cellRenderer: (cellIdx) => {
            if (probLabelMap.has(cellIdx)) {
              return `<span class="cell-center" style="font-size:0.82rem; color:var(--on-surface);">${probLabelMap.get(cellIdx)}</span>`;
            }
            return ``;
          }
        });

        const distText = dist.map(t =>
          `p(${stateName(t.next)}, ${t.reward >= 0 ? `+` : ``}${t.reward.toFixed(2)} | ${stateName(s)}, ${ACTIONS[a].arrow}) = ${t.prob.toFixed(2)}`
        ).join(`  ·  `);

        panel.innerHTML = `
          <div class="grid-panel-head">
            <div>
              <p class="grid-panel-kicker">Interactive 5×5 Grid World</p>
              <h3 class="grid-panel-title">Transition &amp; Reward Dynamics p(s′, r | s, a)</h3>
            </div>
            <div class="seg-group" role="group" aria-label="Movement uncertainty">
              <button type="button" class="btn ${appState.slipProb === 0 ? `active-seg` : ``}" onclick="setSlideSlip(0)">0% Slip</button>
              <button type="button" class="btn ${appState.slipProb > 0 ? `active-seg` : ``}" onclick="setSlideSlip(0.2)">20% Slip</button>
            </div>
          </div>
          <div class="grid-toolbar">
            <span style="font-size:0.84rem; font-weight:600;">Test action from ${stateName(s)}:</span>
            <div class="dpad">
              ${ACTIONS.map(act => `<button type="button" class="btn ${a === act.id ? `primary` : ``}" onclick="setSelectedAction(${act.id})">${act.arrow}</button>`).join(``)}
            </div>
          </div>
          <div class="grid-board-wrap">
            ${gridHtml}
            ${gridLegendHtml([`<span class="legend-item"><i class="swatch goal"></i> Intended</span>`, `<span class="legend-item"><i class="swatch slip"></i> Lateral slip</span>`])}
          </div>
          <div class="readout-box">
            <div style="font-family:var(--font-mono); font-size:0.8rem; color:var(--on-surface);">${distText}</div>
            <div style="font-size:0.82rem; color:var(--on-surface-variant);">Click any non-terminal cell and action arrow to inspect how <span class="math-var">p</span>(<span class="math-var">s′, r | s, a</span>) splits probability mass.</div>
          </div>
        `;
        return;
      }

      // SLIDE 5: Return and Discount
      if (n === 5) {
        const g = appState.gamma;
        const pathSet = new Set(SAMPLE_PATH_TO_GOAL);
        const gridHtml = buildGridHtml({
          pathSet,
          cellRenderer: (cellIdx) => {
            const stepIdx = SAMPLE_PATH_TO_GOAL.indexOf(cellIdx);
            if (stepIdx >= 0 && stepIdx < SAMPLE_PATH_TO_GOAL.length - 1) {
              const nextCell = SAMPLE_PATH_TO_GOAL[stepIdx + 1];
              const act = ACTIONS.find(a => stepDeterministic(cellIdx, a.id).next === nextCell);
              return `<span class="cell-center big-arrow">${act ? act.arrow : ``}</span>`;
            }
            return ``;
          }
        });

        let stepCostSum = 0;
        for (let k = 0; k < 7; k++) stepCostSum += Math.pow(g, k) * LIVING_REWARD;
        const goalDisc = Math.pow(g, 7) * 1.0;
        const totalG = stepCostSum + goalDisc;

        panel.innerHTML = `
          <div class="grid-panel-head">
            <div>
              <p class="grid-panel-kicker">Interactive 5×5 Grid World</p>
              <h3 class="grid-panel-title">Discounted Return Along 8-Step Path</h3>
            </div>
            <span class="chip">G₀ = ${totalG >= 0 ? `+` : ``}${totalG.toFixed(3)}</span>
          </div>
          <div class="grid-board-wrap">
            ${gridHtml}
            ${gridLegendHtml()}
          </div>
          <div class="slider-group">
            <div class="slider-item">
              <label for="slide5-gamma">Discount factor γ <output id="slide5-gamma-out">${g.toFixed(2)}</output></label>
              <input id="slide5-gamma" type="range" min="0" max="0.99" step="0.01" value="${g}" oninput="setGammaFromSlider(this.value)">
              <span class="slider-hint">Notice how low γ shrinks the distant +1 goal reward at step 8.</span>
            </div>
          </div>
          <div class="readout-box">
            <div class="readout-grid">
              <div class="readout-cell"><small>Steps 1–7 (−0.04)</small><strong>${stepCostSum.toFixed(3)}</strong></div>
              <div class="readout-cell"><small>Step 8 (+1 · γ⁷)</small><strong>+${goalDisc.toFixed(3)}</strong></div>
              <div class="readout-cell"><small>Weight γ⁷</small><strong>${Math.pow(g, 7).toFixed(3)}</strong></div>
              <div class="readout-cell"><small>Total Return G₀</small><strong>${totalG >= 0 ? `+` : ``}${totalG.toFixed(3)}</strong></div>
            </div>
          </div>
        `;
        return;
      }

      // SLIDE 6: Policy (Deterministic vs. Stochastic)
      if (n === 6) {
        const optQ = solveOptimalQ(appState.gamma, appState.slipProb);
        const isDet = appState.policyMode === `deterministic`;
        const sSel = isAccessible(appState.selectedState) && !isTerminal(appState.selectedState) ? appState.selectedState : START;

        const gridHtml = buildGridHtml({
          selectedState: sSel,
          cellRenderer: (cellIdx) => {
            if (isDet) {
              const ba = deterministicBestAction(optQ[cellIdx]);
              return `<span class="cell-center big-arrow">${ACTIONS[ba].arrow}</span>`;
            } else {
              const probs = getPolicyProbs(cellIdx, `optimal_soft`, optQ);
              const maxP = Math.max(...probs);
              return `<div class="q-quads">
                <span class="q-quad u ${probs[0] === maxP ? `best` : ``}">${Math.round(probs[0]*100)}%</span>
                <span class="q-quad r ${probs[1] === maxP ? `best` : ``}">${Math.round(probs[1]*100)}%</span>
                <span class="q-quad d ${probs[2] === maxP ? `best` : ``}">${Math.round(probs[2]*100)}%</span>
                <span class="q-quad l ${probs[3] === maxP ? `best` : ``}">${Math.round(probs[3]*100)}%</span>
              </div>`;
            }
          }
        });

        const selProbs = getPolicyProbs(sSel, isDet ? `optimal_soft` : `optimal_soft`, optQ);
        const selBest = deterministicBestAction(optQ[sSel]);

        panel.innerHTML = `
          <div class="grid-panel-head">
            <div>
              <p class="grid-panel-kicker">Interactive 5×5 Grid World</p>
              <h3 class="grid-panel-title">${isDet ? `Deterministic Policy π(s) = a` : `Stochastic Policy π(a | s)`}</h3>
            </div>
            <div class="seg-group" role="group" aria-label="Policy type">
              <button type="button" class="btn ${isDet ? `active-seg` : ``}" onclick="setPolicyMode('deterministic')">Deterministic</button>
              <button type="button" class="btn ${!isDet ? `active-seg` : ``}" onclick="setPolicyMode('stochastic')">Stochastic</button>
            </div>
          </div>
          <div class="grid-board-wrap">
            ${gridHtml}
            ${gridLegendHtml()}
          </div>
          <div class="readout-box">
            ${isDet
              ? `<div><strong>Selected state ${stateName(sSel)}:</strong> Deterministic rule outputs <span class="math-mono">π(${stateName(sSel)}) = ${ACTIONS[selBest].arrow} (${ACTIONS[selBest].label})</span> with probability 1.</div>`
              : `<div class="readout-grid">
                   ${ACTIONS.map((act, i) => `<div class="readout-cell"><small>π(${act.arrow}|${stateName(sSel)})</small><strong>${selProbs[i].toFixed(2)}</strong></div>`).join(``)}
                 </div>`
            }
          </div>
        `;
        return;
      }

      // SLIDE 7: Value Functions V^π(s) and Q^π(s, a)
      if (n === 7) {
        const evalRes = evaluatePolicy(appState.gamma, appState.slipProb, appState.evalPolicyKind);
        const sSel = isAccessible(appState.selectedState) && !isTerminal(appState.selectedState) ? appState.selectedState : 3;
        const isV = appState.valueMode === `V`;

        const gridHtml = buildGridHtml({
          selectedState: sSel,
          heatFn: (s) => heatClassForValue(evalRes.V[s]),
          cellRenderer: (cellIdx) => {
            if (isV) {
              return `<span class="cell-center" style="font-size:0.78rem;">${evalRes.V[cellIdx].toFixed(2)}</span>`;
            } else {
              const qRow = evalRes.Q[cellIdx];
              const maxQ = Math.max(...qRow);
              return `<div class="q-quads">
                <span class="q-quad u ${Math.abs(qRow[0]-maxQ)<1e-6 ? `best` : ``}">${qRow[0].toFixed(2)}</span>
                <span class="q-quad r ${Math.abs(qRow[1]-maxQ)<1e-6 ? `best` : ``}">${qRow[1].toFixed(2)}</span>
                <span class="q-quad d ${Math.abs(qRow[2]-maxQ)<1e-6 ? `best` : ``}">${qRow[2].toFixed(2)}</span>
                <span class="q-quad l ${Math.abs(qRow[3]-maxQ)<1e-6 ? `best` : ``}">${qRow[3].toFixed(2)}</span>
              </div>`;
            }
          }
        });

        const piProbs = getPolicyProbs(sSel, appState.evalPolicyKind, evalRes.optQ);

        panel.innerHTML = `
          <div class="grid-panel-head">
            <div>
              <p class="grid-panel-kicker">Interactive 5×5 Grid World</p>
              <h3 class="grid-panel-title">${isV ? `State Values V<sup>π</sup>(s)` : `Action Values Q<sup>π</sup>(s, a)`}</h3>
            </div>
            <div class="seg-group" role="group" aria-label="Value type">
              <button type="button" class="btn ${isV ? `active-seg` : ``}" onclick="setValueMode('V')">V<sup>π</sup>(s)</button>
              <button type="button" class="btn ${!isV ? `active-seg` : ``}" onclick="setValueMode('Q')">Q<sup>π</sup>(s,a)</button>
            </div>
          </div>
          <div class="grid-toolbar">
            <span style="font-size:0.84rem; font-weight:600;">Policy π:</span>
            <div class="seg-group" role="group" aria-label="Evaluated policy">
              <button type="button" class="btn ${appState.evalPolicyKind === `optimal_soft` ? `active-seg` : ``}" onclick="setEvalPolicyKind('optimal_soft')">ε-Soft Optimal</button>
              <button type="button" class="btn ${appState.evalPolicyKind === `random` ? `active-seg` : ``}" onclick="setEvalPolicyKind('random')">Uniform Random</button>
            </div>
          </div>
          <div class="grid-board-wrap">
            ${gridHtml}
            ${gridLegendHtml()}
          </div>
          <div class="readout-box">
            <div style="font-size:0.84rem;">
              <strong>At ${stateName(sSel)}:</strong>
              <span class="math-mono">V<sup>π</sup>(${stateName(sSel)}) = ${evalRes.V[sSel].toFixed(3)}</span> =
              ∑<sub>a</sub> π(a|s) Q<sup>π</sup>(s,a)
            </div>
            <div class="readout-grid">
              ${ACTIONS.map((act, i) => `<div class="readout-cell"><small>Q<sup>π</sup>(${stateName(sSel)},${act.arrow}) [π=${piProbs[i].toFixed(2)}]</small><strong>${evalRes.Q[sSel][i].toFixed(2)}</strong></div>`).join(``)}
            </div>
          </div>
        `;
        return;
      }

      // SLIDE 8: Bellman Expectation Equation (NEW)
      if (n === 8) {
        const evalRes = evaluatePolicy(appState.gamma, appState.slipProb, appState.evalPolicyKind);
        const sSel = isAccessible(appState.selectedState) && !isTerminal(appState.selectedState) ? appState.selectedState : 3;
        const piProbs = getPolicyProbs(sSel, appState.evalPolicyKind, evalRes.optQ);
        const neighbors = new Set();
        for (let a = 0; a < 4; a++) {
          for (const t of getTransitionDist(sSel, a, appState.slipProb)) neighbors.add(t.next);
        }

        const gridHtml = buildGridHtml({
          selectedState: sSel,
          pathSet: neighbors,
          heatFn: (s) => heatClassForValue(evalRes.V[s]),
          cellRenderer: (cellIdx) => `<span class="cell-center" style="font-size:0.78rem;">${evalRes.V[cellIdx].toFixed(2)}</span>`
        });

        const terms = ACTIONS.map((act, a) => {
          const dist = getTransitionDist(sSel, a, appState.slipProb);
          let expQ = 0;
          for (const t of dist) {
            const vNext = isTerminal(t.next) ? 0 : evalRes.V[t.next];
            expQ += t.prob * (t.reward + appState.gamma * vNext);
          }
          return `${piProbs[a].toFixed(2)}×(${expQ.toFixed(2)})`;
        }).join(` + `);

        panel.innerHTML = `
          <div class="grid-panel-head">
            <div>
              <p class="grid-panel-kicker">Interactive 5×5 Grid World</p>
              <h3 class="grid-panel-title">One-Step Bellman Expectation Backup for V<sup>π</sup>(s)</h3>
            </div>
            <div class="seg-group" role="group" aria-label="Evaluated policy">
              <button type="button" class="btn ${appState.evalPolicyKind === `optimal_soft` ? `active-seg` : ``}" onclick="setEvalPolicyKind('optimal_soft')">ε-Soft Optimal</button>
              <button type="button" class="btn ${appState.evalPolicyKind === `random` ? `active-seg` : ``}" onclick="setEvalPolicyKind('random')">Uniform Random</button>
            </div>
          </div>
          <div class="grid-board-wrap">
            ${gridHtml}
            ${gridLegendHtml()}
          </div>
          <div class="readout-box">
            <div style="font-size:0.84rem; font-weight:700; color:var(--secondary);">
              Bellman check at ${stateName(sSel)} (outlined cells = successor states s′):
            </div>
            <div style="font-family:var(--font-mono); font-size:0.78rem; color:var(--on-surface);">
              V<sup>π</sup>(${stateName(sSel)}) = ${terms} = <strong>${evalRes.V[sSel].toFixed(3)}</strong>
            </div>
          </div>
        `;
        return;
      }

      // SLIDE 9: Bellman Optimality Equation Q*(s, a)
      if (n === 9) {
        const sSel = isAccessible(appState.selectedState) && !isTerminal(appState.selectedState) ? appState.selectedState : 3;
        const gridHtml = buildGridHtml({
          selectedState: sSel,
          heatFn: (s) => heatClassForValue(Math.max(...appState.viQ[s])),
          cellRenderer: (cellIdx) => {
            const qRow = appState.viQ[cellIdx];
            const maxQ = Math.max(...qRow);
            return `<div class="q-quads">
              <span class="q-quad u ${Math.abs(qRow[0]-maxQ)<1e-6 && maxQ !== 0 ? `best` : ``}">${qRow[0].toFixed(2)}</span>
              <span class="q-quad r ${Math.abs(qRow[1]-maxQ)<1e-6 && maxQ !== 0 ? `best` : ``}">${qRow[1].toFixed(2)}</span>
              <span class="q-quad d ${Math.abs(qRow[2]-maxQ)<1e-6 && maxQ !== 0 ? `best` : ``}">${qRow[2].toFixed(2)}</span>
              <span class="q-quad l ${Math.abs(qRow[3]-maxQ)<1e-6 && maxQ !== 0 ? `best` : ``}">${qRow[3].toFixed(2)}</span>
            </div>`;
          }
        });

        const bestA = deterministicBestAction(appState.viQ[sSel]);
        const bestQ = Math.max(...appState.viQ[sSel]);

        panel.innerHTML = `
          <div class="grid-panel-head">
            <div>
              <p class="grid-panel-kicker">Interactive 5×5 Grid World</p>
              <h3 class="grid-panel-title">Value Iteration for Q*(s, a)</h3>
            </div>
            <span class="chip info">Iteration k = ${appState.viK}</span>
          </div>
          <div class="grid-toolbar">
            <button type="button" class="btn primary" onclick="stepValueIteration()">Step Iteration (+1)</button>
            <button type="button" class="btn green" onclick="convergeValueIteration()">Converge Q*</button>
            <button type="button" class="btn" onclick="resetValueIteration()">Reset Q₀ = 0</button>
          </div>
          <div class="grid-board-wrap">
            ${gridHtml}
            ${gridLegendHtml()}
          </div>
          <div class="readout-box">
            <div class="readout-grid">
              <div class="readout-cell"><small>State s</small><strong>${stateName(sSel)}</strong></div>
              <div class="readout-cell"><small>Best Action a*</small><strong>${ACTIONS[bestA].arrow} ${ACTIONS[bestA].label}</strong></div>
              <div class="readout-cell"><small>V<sub>k</sub>(s) = max Q</small><strong>${bestQ.toFixed(3)}</strong></div>
              <div class="readout-cell"><small>Backups / Sweep</small><strong>80 pairs</strong></div>
            </div>
          </div>
        `;
        return;
      }

      // SLIDE 10: Dynamic Programming vs. Reinforcement Learning (NEW)
      if (n === 10) {
        const showDP = appState.dpVsRlMode === `dp`;
        const tableToShow = showDP ? appState.viQ : appState.qlQ;
        const gridHtml = buildGridHtml({
          agentPos: showDP ? null : appState.qlAgentPos,
          selectedState: appState.selectedState,
          heatFn: (s) => heatClassForValue(Math.max(...tableToShow[s])),
          cellRenderer: (cellIdx) => {
            const v = Math.max(...tableToShow[cellIdx]);
            const ba = deterministicBestAction(tableToShow[cellIdx]);
            const allZero = tableToShow[cellIdx].every(x => Math.abs(x) < 1e-9);
            return `<span class="cell-center" style="font-size:0.78rem;">${allZero ? `0.00` : `${ACTIONS[ba].arrow} ${v.toFixed(2)}`}</span>`;
          }
        });

        panel.innerHTML = `
          <div class="grid-panel-head">
            <div>
              <p class="grid-panel-kicker">Interactive 5×5 Grid World</p>
              <h3 class="grid-panel-title">${showDP ? `DP: Full-Model Sweeps` : appState.dpVsRlMode === `rl` ? `RL: Sampled Online Updates` : `DP Sweeps vs. RL Sample Steps`}</h3>
            </div>
            <div class="seg-group" role="group" aria-label="Inspect DP or RL">
              <button type="button" class="btn ${appState.dpVsRlMode === `compare` ? `active-seg` : ``}" onclick="setDpVsRlMode('compare')">Compare</button>
              <button type="button" class="btn ${appState.dpVsRlMode === `dp` ? `active-seg` : ``}" onclick="setDpVsRlMode('dp')">DP Grid</button>
              <button type="button" class="btn ${appState.dpVsRlMode === `rl` ? `active-seg` : ``}" onclick="setDpVsRlMode('rl')">RL Grid</button>
            </div>
          </div>
          <div class="grid-toolbar">
            <button type="button" class="btn" onclick="triggerSingleDPSweep(); setDpVsRlMode('dp');">Run 1 DP Sweep (80 pairs)</button>
            <button type="button" class="btn primary" onclick="triggerSingleRLSample(); setDpVsRlMode('rl');">Run 1 RL Sample (1 pair)</button>
            <button type="button" class="btn green" onclick="trainQLEpisodes(25); setDpVsRlMode('rl');">Train 25 RL Episodes</button>
          </div>
          <div class="grid-board-wrap">
            ${gridHtml}
            ${gridLegendHtml()}
          </div>
          <div class="readout-box">
            <div class="readout-grid">
              <div class="readout-cell"><small>DP Sweeps</small><strong>${appState.dpSweeps} (${appState.dpSweeps * 80} backups)</strong></div>
              <div class="readout-cell"><small>RL Samples</small><strong>${appState.rlSampleCount} updates</strong></div>
              <div class="readout-cell"><small>RL Episodes</small><strong>${appState.qlEpisodes}</strong></div>
              <div class="readout-cell"><small>RL Coverage</small><strong>${Math.round((appState.qlVisitedPairs.size / 80) * 100)}%</strong></div>
            </div>
          </div>
        `;
        return;
      }

      // SLIDE 11: Q-Learning (learn from one observed step)
      if (n === 11) {
        const lu = appState.qlLastUpdate;
        const gridHtml = buildGridHtml({
          agentPos: appState.qlAgentPos,
          selectedState: lu ? lu.s : null,
          heatFn: (s) => heatClassForValue(Math.max(...appState.qlQ[s])),
          cellRenderer: (cellIdx) => {
            const qRow = appState.qlQ[cellIdx];
            const maxQ = Math.max(...qRow);
            const allZero = qRow.every(x => Math.abs(x) < 1e-9);
            return `<div class="q-quads">
              <span class="q-quad u ${!allZero && Math.abs(qRow[0]-maxQ)<1e-6 ? `best` : ``}">${qRow[0].toFixed(2)}</span>
              <span class="q-quad r ${!allZero && Math.abs(qRow[1]-maxQ)<1e-6 ? `best` : ``}">${qRow[1].toFixed(2)}</span>
              <span class="q-quad d ${!allZero && Math.abs(qRow[2]-maxQ)<1e-6 ? `best` : ``}">${qRow[2].toFixed(2)}</span>
              <span class="q-quad l ${!allZero && Math.abs(qRow[3]-maxQ)<1e-6 ? `best` : ``}">${qRow[3].toFixed(2)}</span>
            </div>`;
          }
        });

        const updateDetail = lu
          ? `<div style="font-size:0.83rem; font-weight:700; color:${lu.terminalNext ? `var(--secondary)` : `var(--primary)`};">
               Last step: (${stateName(lu.s)}, ${ACTIONS[lu.a].arrow}, ${lu.r >= 0 ? `+` : ``}${lu.r.toFixed(2)}, ${stateName(lu.sNext)})
               ${lu.terminalNext ? ` — Terminal s′ reached (maxₐ′ Q(s′,a′) = 0)` : ``}
             </div>
             <div style="font-family:var(--font-mono); font-size:0.78rem; color:var(--on-surface);">
               Target = ${lu.r.toFixed(2)} + ${appState.gamma.toFixed(2)}×${lu.nextMax.toFixed(3)} = ${lu.tdTarget.toFixed(3)} &nbsp;|&nbsp;
               δ = ${lu.tdError.toFixed(3)} &nbsp;|&nbsp;
               Q<sub>new</sub> = ${lu.newQ.toFixed(3)}
             </div>`
          : `<div style="font-size:0.84rem; color:var(--on-surface-variant);">
               Click <strong>Step Once</strong> or <strong>Run 1 Episode</strong> to observe a live (s, a, r, s′) transition and watch its TD target, TD error δ, and Q-value update.
             </div>`;

        panel.innerHTML = `
          <div class="grid-panel-head">
            <div>
              <p class="grid-panel-kicker">Interactive 5×5 Grid World</p>
              <h3 class="grid-panel-title">Live Tabular Q-Learning</h3>
            </div>
            <span class="chip">${appState.qlEpisodes} episodes · ${appState.rlSampleCount} steps</span>
          </div>
          <div class="grid-toolbar">
            <button type="button" class="btn primary" onclick="triggerSingleRLSample()">Step Once</button>
            <button type="button" class="btn" onclick="triggerRunQLEpisode()">Run 1 Episode</button>
            <button type="button" class="btn green" onclick="trainQLEpisodes(50)">Train 50 Episodes</button>
            <button type="button" class="btn" onclick="resetQL()">Reset Q</button>
          </div>
          <div class="grid-board-wrap">
            ${gridHtml}
            ${gridLegendHtml()}
          </div>
          <div class="readout-box">
            ${updateDetail}
          </div>
        `;
        return;
      }

      // SLIDE 12: Exploration and the settings alpha, gamma, epsilon
      if (n === 12) {
        const gridHtml = buildGridHtml({
          heatFn: (s) => heatClassForValue(Math.max(...appState.qlQ[s])),
          cellRenderer: (cellIdx) => {
            const qRow = appState.qlQ[cellIdx];
            const allZero = qRow.every(x => Math.abs(x) < 1e-9);
            if (allZero) return `<span class="cell-center" style="font-size:0.76rem; color:var(--on-surface-variant);">0.00</span>`;
            const ba = deterministicBestAction(qRow);
            return `<span class="cell-center big-arrow">${ACTIONS[ba].arrow}</span>`;
          }
        });

        const chartSvg = buildLearningCurveSvg(appState.qlReturns);
        const recentMean = appState.qlReturns.length > 0
          ? (appState.qlReturns.slice(-10).reduce((acc, v) => acc + v, 0) / Math.min(10, appState.qlReturns.length)).toFixed(3)
          : `—`;

        panel.innerHTML = `
          <div class="grid-panel-head">
            <div>
              <p class="grid-panel-kicker">Interactive 5×5 Grid World</p>
              <h3 class="grid-panel-title">Hyperparameters (α, ε) &amp; Discount (γ) Lab</h3>
            </div>
            <span class="chip info">Mean last 10: ${recentMean}</span>
          </div>
          <div class="grid-toolbar">
            <button type="button" class="btn primary" onclick="trainQLEpisodes(25)">Train 25 Episodes</button>
            <button type="button" class="btn green" onclick="trainQLEpisodes(100)">Train 100 Episodes</button>
            <button type="button" class="btn" onclick="resetQL()">Reset Q</button>
          </div>
          <div class="grid-board-wrap">
            ${gridHtml}
          </div>
          <div class="slider-group">
            <div class="slider-item">
              <label for="s12-alpha">Learning rate α (hyperparameter) <output>${appState.alpha.toFixed(2)}</output></label>
              <input id="s12-alpha" type="range" min="0.05" max="1.00" step="0.05" value="${appState.alpha}" oninput="setAlphaFromSlider(this.value)">
            </div>
            <div class="slider-item">
              <label for="s12-epsilon">Exploration ε (hyperparameter) <output>${appState.epsilon.toFixed(2)}</output></label>
              <input id="s12-epsilon" type="range" min="0.00" max="1.00" step="0.05" value="${appState.epsilon}" oninput="setEpsilonFromSlider(this.value)">
            </div>
            <div class="slider-item">
              <label for="s12-gamma">Discount factor γ (problem objective) <output>${appState.gamma.toFixed(2)}</output></label>
              <input id="s12-gamma" type="range" min="0.10" max="0.99" step="0.01" value="${appState.gamma}" oninput="setGammaFromSlider(this.value)">
            </div>
          </div>
          <div class="mini-chart-wrap">
            <div class="mini-chart-head">
              <span>Episode Discounted Return Curve</span>
              <span>${appState.qlEpisodes} episodes</span>
            </div>
            ${chartSvg}
          </div>
        `;
      }
    }

    function buildLearningCurveSvg(returns) {
      const w = 380;
      const h = 90;
      const padL = 28;
      const padR = 8;
      const padT = 8;
      const padB = 14;
      const innerW = w - padL - padR;
      const innerH = h - padT - padB;
      const minY = -1.2;
      const maxY = 0.6;
      const mapY = (val) => {
        const clamped = Math.max(minY, Math.min(maxY, val));
        return padT + ((maxY - clamped) / (maxY - minY)) * innerH;
      };
      const zeroY = mapY(0);

      if (!returns || returns.length === 0) {
        return `<svg class="mini-chart-svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="Episode return learning curve">
          <line x1="${padL}" y1="${zeroY}" x2="${w - padR}" y2="${zeroY}" class="chart-zero-line" />
          <text x="${w / 2}" y="${h / 2 + 4}" class="chart-empty-text">Click Train Episodes to plot learning progress</text>
        </svg>`;
      }

      const pts = returns.map((val, idx) => {
        const x = returns.length === 1 ? padL + innerW / 2 : padL + (idx / (returns.length - 1)) * innerW;
        const y = mapY(val);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      }).join(` `);

      return `<svg class="mini-chart-svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="Episode return learning curve">
        <line x1="${padL}" y1="${padT}" x2="${w - padR}" y2="${padT}" class="chart-grid-line" />
        <line x1="${padL}" y1="${zeroY}" x2="${w - padR}" y2="${zeroY}" class="chart-zero-line" />
        <line x1="${padL}" y1="${h - padB}" x2="${w - padR}" y2="${h - padB}" class="chart-grid-line" />
        <text x="4" y="${padT + 8}" font-size="9" fill="var(--on-surface-variant)">+0.6</text>
        <text x="8" y="${zeroY + 3}" font-size="9" fill="var(--on-surface-variant)">0.0</text>
        <text x="4" y="${h - padB}" font-size="9" fill="var(--on-surface-variant)">−1.2</text>
        <polyline points="${pts}" class="chart-series-line" />
      </svg>`;
    }

    function renderCurrentSlide() {
      const slide = SLIDES[appState.slideIndex];
      if (!slide) return;

      renderLeftColumn(slide);
      renderRightColumn(slide);
      renderDotNav();

      const headerChip = document.getElementById(`section-chip`);
      if (headerChip) headerChip.textContent = slide.section;

      const headerCounter = document.getElementById(`header-counter`);
      if (headerCounter) headerCounter.textContent = `${slide.id} / ${SLIDES.length}`;

      const navCounter = document.getElementById(`nav-counter`);
      if (navCounter) navCounter.textContent = `${slide.id} / ${SLIDES.length} · ${slide.shortTitle}`;

      const fill = document.getElementById(`progress-fill`);
      if (fill) fill.style.width = `${((slide.id) / SLIDES.length) * 100}%`;

      const prevBtn = document.getElementById(`btn-prev`);
      if (prevBtn) prevBtn.disabled = appState.slideIndex === 0;

      const nextBtn = document.getElementById(`btn-next`);
      if (nextBtn) {
        nextBtn.disabled = appState.slideIndex === SLIDES.length - 1;
        nextBtn.textContent = appState.slideIndex === SLIDES.length - 1 ? `End of Basics` : `Next →`;
      }
    }

    document.addEventListener(`keydown`, function (e) {
      const tag = document.activeElement ? document.activeElement.tagName : ``;
      if (tag === `INPUT` || tag === `TEXTAREA` || tag === `SELECT`) return;
      if (e.key === `ArrowRight`) {
        e.preventDefault();
        nextSlide();
      } else if (e.key === `ArrowLeft`) {
        e.preventDefault();
        prevSlide();
      }
    });

    // Initial render
    renderCurrentSlide();
