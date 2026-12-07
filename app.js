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

// Clean mid-learning value snapshot for Slide 13 (1-step DP vs RL comparison)
const SNAPSHOT_V = [
  0.05, 0.10, 0.20, 1.00, 0.00,
  0.00, 0.05, 0.00, 0.60, 1.00,
  0.00, 0.00, 0.00, 0.30, 0.00,
  0.00, 0.00, 0.00, 0.15, 0.05,
  0.00, 0.00, 0.05, 0.10, 0.05
];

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

  // Slide 7, 8 & 9 view toggles
  valueMode: `V`,
  bellmanExpMode: `V`,
  optViewMode: `V`,
  evalPolicyKind: `optimal_soft`, // 'random' | 'optimal_soft'

  // Slide 12: Value iteration state
  viK: 0,
  viQ: createZeroQTable(),
  viPrevQ: createZeroQTable(),

  // Slide 10: DP vs RL toggle ('dp' | 'rl')
  dpVsRlMode: `dp`,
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
  qlStepsInEp: 0,

  // Slide 13: 1-step DP vs RL comparison state
  cmpState: 2,
  cmpAction: 1,
  cmpStochastic: false,
  cmpSampledOutcome: null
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
      `<strong>Agent &amp; Environment:</strong> The <strong>agent</strong> is the learner and decision-maker; the <strong>environment</strong> comprises everything outside the agent's direct control that it interacts with.`,
      `<strong>Continuous interaction loop:</strong> At each discrete time step <span class="math-var">t</span> = 0, 1, 2, …, the agent observes state <span class="math-var">S<sub>t</sub></span>, selects an action <span class="math-var">A<sub>t</sub></span>, and receives a scalar reward <span class="math-var">R<sub>t+1</sub></span> together with the next state <span class="math-var">S<sub>t+1</sub></span>.`,
      `<strong>Goal over time:</strong> The agent aims to maximize cumulative reward over the full course of interaction, not merely the next immediate step.`
    ],
    formulaLabel: `Agent–Environment Interaction Loop`,
    formulaHtml: `
          <svg class="loop-diagram-svg" viewBox="0 0 480 214" role="img" aria-label="Agent and Environment interaction loop showing Action A_t, Reward R_t and R_{t+1}, and State S_t and S_{t+1}">
            <defs>
              <marker id="loop-arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="var(--on-surface)" />
              </marker>
              <marker id="loop-arrow-primary" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="var(--primary)" />
              </marker>
            </defs>

            <!-- Agent Box -->
            <rect x="195" y="14" width="120" height="44" rx="8" fill="var(--background)" stroke="var(--primary)" stroke-width="2" />
            <text x="255" y="41" text-anchor="middle" font-family="var(--font-headline)" font-size="15" font-weight="800" fill="var(--on-surface)">Agent</text>

            <!-- Environment Box -->
            <rect x="185" y="154" width="140" height="44" rx="8" fill="var(--background)" stroke="var(--secondary)" stroke-width="2" />
            <text x="255" y="181" text-anchor="middle" font-family="var(--font-headline)" font-size="15" font-weight="800" fill="var(--on-surface)">Environment</text>

            <!-- Right path: Action A_t -->
            <path d="M 315 36 L 404 36 L 404 176 L 329 176" fill="none" stroke="var(--primary)" stroke-width="2" marker-end="url(#loop-arrow-primary)" />
            <text x="415" y="100" font-family="var(--font-label)" font-size="12" font-weight="700" fill="var(--primary)">Action</text>
            <text x="415" y="120" font-family="Georgia, serif" font-style="italic" font-size="15" font-weight="700" fill="var(--on-surface)">A<tspan dy="4" font-size="10.5" font-style="normal">t</tspan></text>

            <!-- Left outer path: State S_{t+1} -> S_t -->
            <path d="M 185 186 L 46 186 L 46 26 L 191 26" fill="none" stroke="var(--on-surface)" stroke-width="1.9" marker-end="url(#loop-arrow)" />
            <text x="116" y="19" text-anchor="middle" font-family="var(--font-label)" font-size="12" font-weight="700" fill="var(--on-surface-variant)">
              State <tspan font-family="Georgia, serif" font-style="italic" font-size="14" fill="var(--on-surface)">S</tspan><tspan dy="3" font-size="10" fill="var(--on-surface)">t</tspan>
            </text>
            <text x="155" y="203" text-anchor="middle" font-family="Georgia, serif" font-style="italic" font-size="14" font-weight="700" fill="var(--on-surface)">S<tspan dy="3.5" font-size="10" font-style="normal">t+1</tspan></text>

            <!-- Left inner path: Reward R_{t+1} -> R_t -->
            <path d="M 185 166 L 88 166 L 88 46 L 191 46" fill="none" stroke="var(--on-surface)" stroke-width="1.9" marker-end="url(#loop-arrow)" />
            <text x="140" y="63" text-anchor="middle" font-family="var(--font-label)" font-size="12" font-weight="700" fill="var(--on-surface-variant)">
              Reward <tspan font-family="Georgia, serif" font-style="italic" font-size="14" fill="var(--on-surface)">R</tspan><tspan dy="3" font-size="10" fill="var(--on-surface)">t</tspan>
            </text>
            <text x="155" y="158" text-anchor="middle" font-family="Georgia, serif" font-style="italic" font-size="14" font-weight="700" fill="var(--on-surface)">R<tspan dy="3.5" font-size="10" font-style="normal">t+1</tspan></text>

            <!-- Time-step vertical dashed boundary -->
            <line x1="122" y1="146" x2="122" y2="205" stroke="var(--secondary)" stroke-width="1.8" stroke-dasharray="4 3" />
          </svg>
        `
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
      `<strong>Where rewards come from:</strong> Rewards are generated by an <strong>external environment rule</strong> that defines the task objective, never chosen or altered by the agent.`,
      `<strong>Learning through interaction:</strong> The agent learns directly by interacting with the environment—trying actions, observing the resulting rewards, and adapting its behavior to maximize cumulative reward.`
    ],
    formulaLabel: `Interaction Trajectory Sequence`,
    formulaBlocks: [
      { tex: String.raw`S_t \longrightarrow A_t \longrightarrow (R_{t+1},\, S_{t+1}) \longrightarrow A_{t+1} \longrightarrow (R_{t+2},\, S_{t+2}) \longrightarrow \cdots` }
    ],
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
        `
  },
  {
    id: 3,
    section: `MDP Foundations`,
    shortTitle: `Markov property`,
    kicker: `Basics · 3 / 12`,
    title: `States, actions and the Markov property`,
    lead: `A state summarizes everything relevant from the past so the agent can decide without memorizing the entire history.`,
    bullets: [
      `<strong>State space 𝓢:</strong> The set of all possible states <span class="math-var">s</span> ∈ 𝓢 that encode the information available to the agent for making a decision at time <span class="math-var">t</span>.`,
      `<strong>Action space 𝓐(<span class="math-var">s</span>):</strong> The set of all actions <span class="math-var">a</span> ∈ 𝓐(<span class="math-var">s</span>) available to the agent when in state <span class="math-var">s</span>.`,
      `<strong>Markov property:</strong> Conditional on the current state and action (<span class="math-var">S<sub>t</sub>, A<sub>t</sub></span>), the joint probability of (<span class="math-var">S<sub>t+1</sub>, R<sub>t+1</sub></span>) is independent of all earlier states and actions.`
    ],
    formulaLabel: `Markov Property (Joint State–Reward Dynamics)`,
    formulaBlocks: [
      { tex: String.raw`P(S_{t+1},\, R_{t+1} \mid S_t,\, A_t) = P(S_{t+1},\, R_{t+1} \mid S_0,\, A_0,\, \dots,\, S_t,\, A_t)` }
    ],
    formulaHtml: `
          <span class="math-var">P</span>(<span class="math-var">S<sub>t+1</sub></span>, <span class="math-var">R<sub>t+1</sub></span> | <span class="math-var">S<sub>t</sub></span>, <span class="math-var">A<sub>t</sub></span>)
          <span class="math-op">=</span>
          <span class="math-var">P</span>(<span class="math-var">S<sub>t+1</sub></span>, <span class="math-var">R<sub>t+1</sub></span> | <span class="math-var">S</span><sub>0</sub>, <span class="math-var">A</span><sub>0</sub>, …, <span class="math-var">S<sub>t</sub></span>, <span class="math-var">A<sub>t</sub></span>)
        `
  },
  {
    id: 4,
    section: `MDP Foundations`,
    shortTitle: `Transitions & rewards`,
    kicker: `Basics · 4 / 12`,
    title: `Transitions and rewards: how the environment answers`,
    lead: `A finite Markov Decision Process is governed by its one-step transition-and-reward dynamics.`,
    bullets: [
      `<strong>One-step dynamics <span class="math-var">p</span>(<span class="math-var">s′, r</span> | <span class="math-var">s, a</span>):</strong> Specifies the conditional probability of transitioning to state <span class="math-var">s′</span> ∈ 𝓢 and receiving reward <span class="math-var">r</span> ∈ 𝓡 after taking action <span class="math-var">a</span> ∈ 𝓐(<span class="math-var">s</span>) in state <span class="math-var">s</span>.`,
      `<strong>Known vs. unknown model:</strong> When the complete environment dynamics <span class="math-var">p</span>(<span class="math-var">s′, r</span> | <span class="math-var">s, a</span>) are <strong>known</strong> (and the MDP is finite and tractable), we can compute optimal values directly via <strong>Dynamic Programming (DP)</strong> without sampling. When <span class="math-var">p</span>(<span class="math-var">s′, r</span> | <span class="math-var">s, a</span>) is <strong>unknown</strong>, <strong>model-free Reinforcement Learning (RL)</strong> learns directly from sampled interactions with the environment.`
    ],
    formulaLabel: `MDP One-Step Dynamics`,
    formulaBlocks: [
      { tex: String.raw`p(s', r \mid s, a) = P(S_{t+1} = s',\, R_{t+1} = r \mid S_t = s,\, A_t = a)` }
    ],
    formulaHtml: `
          <span class="math-var">p</span>(<span class="math-var">s′</span>, <span class="math-var">r</span> | <span class="math-var">s</span>, <span class="math-var">a</span>)
          <span class="math-op">=</span>
          <span class="math-var">P</span>(<span class="math-var">S<sub>t+1</sub></span> = <span class="math-var">s′</span>, <span class="math-var">R<sub>t+1</sub></span> = <span class="math-var">r</span> | <span class="math-var">S<sub>t</sub></span> = <span class="math-var">s</span>, <span class="math-var">A<sub>t</sub></span> = <span class="math-var">a</span>)
        `
  },
  {
    id: 5,
    section: `MDP Foundations`,
    shortTitle: `Return & discount`,
    kicker: `Basics · 5 / 12`,
    title: `Return and discount: rewards over time`,
    lead: `In an episodic task, the agent's objective is not a single immediate reward, but the cumulative discounted return until the episode ends.`,
    bullets: [
      `<strong>Episodic return <span class="math-var">G<sub>t</sub></span>:</strong> Each episode terminates at a final time step <span class="math-var">T</span>; the return <span class="math-var">G<sub>t</sub></span> is the discounted sum of all rewards received from step <span class="math-var">t</span> + 1 through termination <span class="math-var">T</span>.`,
      `<strong>Discount factor <span class="math-var">γ</span> ∈ [0, 1]:</strong> Scales each reward received <span class="math-var">k</span> steps ahead by <span class="math-var">γ<sup>k</sup></span>, encoding time preference over the episode horizon.`,
      `<strong>Myopic vs. farsighted:</strong> As <span class="math-var">γ</span> → 0, the agent cares only about immediate feedback; as <span class="math-var">γ</span> → 1, later rewards carry full weight.`
    ],
    formulaLabel: `Episodic Discounted Return`,
    formulaBlocks: [
      { tex: String.raw`G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \cdots + \gamma^{T-t-1} R_T = \sum_{k=0}^{T-t-1} \gamma^k R_{t+k+1}` }
    ],
    formulaHtml: `
          <span class="math-var">G<sub>t</sub></span>
          <span class="math-op">=</span>
          <span class="math-var">R<sub>t+1</sub></span> + <span class="math-var">γ R<sub>t+2</sub></span> + <span class="math-var">γ</span><sup>2</sup><span class="math-var">R<sub>t+3</sub></span> + ··· + <span class="math-var">γ<sup>T−t−1</sup> R<sub>T</sub></span>
          <span class="math-op">=</span>
          ∑<sub><span class="math-var">k</span>=0</sub><sup><span class="math-var">T−t</span>−1</sup> <span class="math-var">γ<sup>k</sup> R<sub>t+k+1</sub></span>
        `
  },
  {
    id: 6,
    section: `MDP Foundations`,
    shortTitle: `Policy π`,
    kicker: `Basics · 6 / 12`,
    title: `Policy: the agent's rule of behaviour`,
    lead: `A policy is the decision rule mapping observed states to actions—defining how the agent behaves in every situation.`,
    bullets: [
      `<strong>Stochastic policy:</strong> Assigns a probability distribution over actions given the current state, <span class="math-var">π</span>(<span class="math-var">a</span> | <span class="math-var">s</span>) = <span class="math-var">P</span>(<span class="math-var">A<sub>t</sub></span> = <span class="math-var">a</span> | <span class="math-var">S<sub>t</sub></span> = <span class="math-var">s</span>).`,
      `<strong>Deterministic policy:</strong> A special case that maps each state directly to one chosen action, <span class="math-var">π</span>(<span class="math-var">s</span>) = <span class="math-var">a</span> (equivalent to placing probability 1 on action <span class="math-var">a</span>).`,
      `<strong>Goal of learning:</strong> Find an optimal policy <span class="math-var">π*</span> that maximizes expected return from every state.`
    ],
    formulaLabel: `Stochastic vs. Deterministic Policy`,
    formulaBlocks: [
      { tag: `Stochastic`, tex: String.raw`\pi(a \mid s) = P(A_t = a \mid S_t = s)` },
      { tag: `Deterministic`, tex: String.raw`\pi(s) = a \quad {\small\text{(probability 1 on a single action)}}` }
    ],
    formulaHtml: `
          <div class="formula-stack">
            <div>Stochastic: &nbsp;<span class="math-var">π</span>(<span class="math-var">a</span> | <span class="math-var">s</span>) <span class="math-op">=</span> <span class="math-var">P</span>(<span class="math-var">A<sub>t</sub></span> = <span class="math-var">a</span> | <span class="math-var">S<sub>t</sub></span> = <span class="math-var">s</span>)</div>
            <div>Deterministic: &nbsp;<span class="math-var">π</span>(<span class="math-var">s</span>) <span class="math-op">=</span> <span class="math-var">a</span> &nbsp;<span style="font-size:0.92rem; color:var(--on-surface-variant);">(probability 1 on a single action)</span></div>
          </div>
        `
  },
  {
    id: 7,
    section: `Values & Bellman`,
    shortTitle: `Value functions`,
    kicker: `Basics · 7 / 12`,
    title: `Value functions: how good is a state or an action?`,
    lead: `Value functions evaluate how much discounted return an agent can expect when following a specified policy π.`,
    bullets: [
      `<strong>State-value function <span class="math-var">V<sup>π</sup></span>(<span class="math-var">s</span>):</strong> The expected return starting in state <span class="math-var">s</span> and following policy <span class="math-var">π</span> thereafter. It answers: <em>“How good is it to be in state <span class="math-var">s</span> if I keep following <span class="math-var">π</span>?”</em>`,
      `<strong>Action-value function <span class="math-var">Q<sup>π</sup></span>(<span class="math-var">s, a</span>):</strong> The expected return starting in state <span class="math-var">s</span>, taking action <span class="math-var">a</span> at step <span class="math-var">t</span>, and following <span class="math-var">π</span> from step <span class="math-var">t</span> + 1 onward. It answers: <em>“What happens if I try action <span class="math-var">a</span> right now, then return to <span class="math-var">π</span>?”</em>`,
      `<strong>Relationship between <span class="math-var">V<sup>π</sup></span> and <span class="math-var">Q<sup>π</sup></span>:</strong> <span class="math-var">V<sup>π</sup></span>(<span class="math-var">s</span>) = ∑<sub><span class="math-var">a</span></sub> <span class="math-var">π</span>(<span class="math-var">a</span> | <span class="math-var">s</span>) <span class="math-var">Q<sup>π</sup></span>(<span class="math-var">s, a</span>) — a state's value is the policy-weighted average of its action values.`
    ],
    formulaLabel: `State-Value and Action-Value Functions under Policy π`,
    formulaBlocks: [
      { tag: `State-Value`, tex: String.raw`V^{\pi}(s) = \mathbb{E}_{\pi}\!\left[\,G_t \;\middle|\; S_t = s\,\right]` },
      { tag: `Action-Value`, tex: String.raw`Q^{\pi}(s, a) = \mathbb{E}_{\pi}\!\left[\,G_t \;\middle|\; S_t = s,\; A_t = a\,\right]` }
    ],
    formulaHtml: `
          <div class="formula-stack">
            <div><span class="math-var">V<sup>π</sup></span>(<span class="math-var">s</span>) <span class="math-op">=</span> 𝔼<sub><span class="math-var">π</span></sub>[<span class="math-var">G<sub>t</sub></span> | <span class="math-var">S<sub>t</sub></span> = <span class="math-var">s</span>]</div>
            <div><span class="math-var">Q<sup>π</sup></span>(<span class="math-var">s, a</span>) <span class="math-op">=</span> 𝔼<sub><span class="math-var">π</span></sub>[<span class="math-var">G<sub>t</sub></span> | <span class="math-var">S<sub>t</sub></span> = <span class="math-var">s</span>, <span class="math-var">A<sub>t</sub></span> = <span class="math-var">a</span>]</div>
          </div>
        `
  },
  {
    id: 8,
    section: `Values & Bellman`,
    shortTitle: `Bellman expectation`,
    kicker: `Basics · 8 / 12`,
    title: `The Bellman expectation equations`,
    lead: `The Bellman expectation equations express the value of a state (or state–action pair) in terms of the immediate reward and the expected value of the next state.`,
    formulaFirst: true,
    bullets: [
      `<strong>Interpreting <span class="math-var">V<sup>π</sup></span>(<span class="math-var">s</span>):</strong> The value of state <span class="math-var">s</span> equals the expected immediate reward <span class="math-var">R<sub>t+1</sub></span> plus the discounted value of the next state <span class="math-var">γ V<sup>π</sup></span>(<span class="math-var">S<sub>t+1</sub></span>). Expanding the expectation averages over both the policy's action choices <span class="math-var">π</span>(<span class="math-var">a</span> | <span class="math-var">s</span>) and the environment dynamics <span class="math-var">p</span>(<span class="math-var">s′, r</span> | <span class="math-var">s, a</span>).`,
      `<strong>Interpreting <span class="math-var">Q<sup>π</sup></span>(<span class="math-var">s, a</span>):</strong> With action <span class="math-var">a</span> already chosen in state <span class="math-var">s</span>, its value equals the expected immediate reward <span class="math-var">R<sub>t+1</sub></span> plus the discounted value of the next state–action pair <span class="math-var">γ Q<sup>π</sup></span>(<span class="math-var">S<sub>t+1</sub>, A<sub>t+1</sub></span>), averaged over <span class="math-var">p</span>(<span class="math-var">s′, r</span> | <span class="math-var">s, a</span>) and the next action <span class="math-var">π</span>(<span class="math-var">a′</span> | <span class="math-var">s′</span>).`
    ],
    formulaLabel: `Bellman Expectation Equations for V^π and Q^π`,
    formulaBlocks: [
      {
        tag: `State-Value`,
        tex: String.raw`\begin{aligned}
V^{\pi}(s) &= \mathbb{E}_{\pi}\!\left[\,R_{t+1} + \gamma V^{\pi}(S_{t+1}) \;\middle|\; S_t = s\,\right] \\[5pt]
           &= \sum_{a} \pi(a \mid s) \sum_{s',\, r} p(s', r \mid s, a)\,\big[\,r + \gamma V^{\pi}(s')\,\big]
\end{aligned}`
      },
      {
        tag: `Action-Value`,
        tex: String.raw`\begin{aligned}
Q^{\pi}(s, a) &= \mathbb{E}_{\pi}\!\left[\,R_{t+1} + \gamma Q^{\pi}(S_{t+1}, A_{t+1}) \;\middle|\; S_t = s,\; A_t = a\,\right] \\[5pt]
              &= \sum_{s',\, r} p(s', r \mid s, a)\,\Big[\,r + \gamma \sum_{a'} \pi(a' \mid s')\, Q^{\pi}(s', a')\,\Big]
\end{aligned}`
      }
    ],
    formulaHtml: `
          <div class="formula-stack">
            <div class="formula-eq-group">
              <div><span class="math-var">V<sup>π</sup></span>(<span class="math-var">s</span>) <span class="math-op">=</span> 𝔼<sub><span class="math-var">π</span></sub>[<span class="math-var">R<sub>t+1</sub></span> + <span class="math-var">γ V<sup>π</sup></span>(<span class="math-var">S<sub>t+1</sub></span>) | <span class="math-var">S<sub>t</sub></span> = <span class="math-var">s</span>]</div>
              <div class="formula-cont"><span class="math-op">=</span> ∑<sub><span class="math-var">a</span></sub> <span class="math-var">π</span>(<span class="math-var">a</span> | <span class="math-var">s</span>) ∑<sub><span class="math-var">s′, r</span></sub> <span class="math-var">p</span>(<span class="math-var">s′, r</span> | <span class="math-var">s, a</span>) [<span class="math-var">r</span> + <span class="math-var">γ V<sup>π</sup></span>(<span class="math-var">s′</span>)]</div>
            </div>
            <div class="formula-eq-group">
              <div><span class="math-var">Q<sup>π</sup></span>(<span class="math-var">s, a</span>) <span class="math-op">=</span> 𝔼<sub><span class="math-var">π</span></sub>[<span class="math-var">R<sub>t+1</sub></span> + <span class="math-var">γ Q<sup>π</sup></span>(<span class="math-var">S<sub>t+1</sub>, A<sub>t+1</sub></span>) | <span class="math-var">S<sub>t</sub></span> = <span class="math-var">s</span>, <span class="math-var">A<sub>t</sub></span> = <span class="math-var">a</span>]</div>
              <div class="formula-cont"><span class="math-op">=</span> ∑<sub><span class="math-var">s′, r</span></sub> <span class="math-var">p</span>(<span class="math-var">s′, r</span> | <span class="math-var">s, a</span>) [<span class="math-var">r</span> + <span class="math-var">γ</span> ∑<sub><span class="math-var">a′</span></sub> <span class="math-var">π</span>(<span class="math-var">a′</span> | <span class="math-var">s′</span>) <span class="math-var">Q<sup>π</sup></span>(<span class="math-var">s′, a′</span>)]</div>
            </div>
          </div>
        `
  },
  {
    id: 9,
    section: `Values & Bellman`,
    shortTitle: `Bellman optimality`,
    kicker: `Basics · 9 / 12`,
    title: `The Bellman optimality equations`,
    lead: `An optimal policy achieves the highest possible expected return from every state, uniquely characterizing the optimal value functions V* and Q*.`,
    bullets: [
      `<strong>Optimal state-value function <span class="math-var">V*</span>(<span class="math-var">s</span>):</strong> The <strong>maximum expected cumulative reward over the remaining horizon</strong> starting from <span class="math-var">s</span>, <span class="math-var">V*</span>(<span class="math-var">s</span>) = max<sub><span class="math-var">π</span></sub> <span class="math-var">V<sup>π</sup></span>(<span class="math-var">s</span>). Note that max<sub><span class="math-var">a</span>∈𝓐(<span class="math-var">s</span>)</sub> optimizes over <strong>available actions</strong> before uncertainty resolves—not over realized future outcomes.`,
      `<strong>Optimal action-value function <span class="math-var">Q*</span>(<span class="math-var">s, a</span>):</strong> Defined as <span class="math-var">Q*</span>(<span class="math-var">s, a</span>) = max<sub><span class="math-var">π</span></sub> <span class="math-var">Q<sup>π</sup></span>(<span class="math-var">s, a</span>), giving the maximum expected cumulative reward after taking action <span class="math-var">a</span> in <span class="math-var">s</span> and acting optimally thereafter.`,
      `<strong>Relations between <span class="math-var">V*</span>, <span class="math-var">Q*</span>, and <span class="math-var">π*</span>:</strong> <span class="math-var">V*</span>(<span class="math-var">s</span>) = max<sub><span class="math-var">a</span>∈𝓐(<span class="math-var">s</span>)</sub> <span class="math-var">Q*</span>(<span class="math-var">s, a</span>), &nbsp; <span class="math-var">Q*</span>(<span class="math-var">s, a</span>) = ∑<sub><span class="math-var">s′, r</span></sub> <span class="math-var">p</span>(<span class="math-var">s′, r</span> | <span class="math-var">s, a</span>)[<span class="math-var">r</span> + <span class="math-var">γ V*</span>(<span class="math-var">s′</span>)], and any greedy policy <span class="math-var">π*</span>(<span class="math-var">s</span>) ∈ arg max<sub><span class="math-var">a</span>∈𝓐(<span class="math-var">s</span>)</sub> <span class="math-var">Q*</span>(<span class="math-var">s, a</span>) is optimal.`
    ],
    formulaLabel: `Bellman Optimality Equations for V* and Q*`,
    formulaBlocks: [
      {
        tag: `Optimal State-Value`,
        tex: String.raw`\begin{aligned}
V^{*}(s) &= \max_{a \in \mathcal{A}(s)}\, \mathbb{E}\!\left[\,R_{t+1} + \gamma V^{*}(S_{t+1}) \;\middle|\; S_t = s,\; A_t = a\,\right] \\[5pt]
         &= \max_{a \in \mathcal{A}(s)} \sum_{s',\, r} p(s', r \mid s, a)\,\big[\,r + \gamma V^{*}(s')\,\big]
\end{aligned}`
      },
      {
        tag: `Optimal Action-Value`,
        tex: String.raw`\begin{aligned}
Q^{*}(s, a) &= \mathbb{E}\!\left[\,R_{t+1} + \gamma \max_{a' \in \mathcal{A}(S_{t+1})} Q^{*}(S_{t+1}, a') \;\middle|\; S_t = s,\; A_t = a\,\right] \\[5pt]
            &= \sum_{s',\, r} p(s', r \mid s, a)\,\Big[\,r + \gamma \max_{a' \in \mathcal{A}(s')} Q^{*}(s', a')\,\Big]
\end{aligned}`
      }
    ],
    formulaHtml: `
          <div class="formula-stack">
            <div class="formula-eq-group">
              <div><span class="math-var">V*</span>(<span class="math-var">s</span>) <span class="math-op">=</span> max<sub><span class="math-var">a</span></sub> 𝔼[<span class="math-var">R<sub>t+1</sub></span> + <span class="math-var">γ V*</span>(<span class="math-var">S<sub>t+1</sub></span>) | <span class="math-var">S<sub>t</sub></span> = <span class="math-var">s</span>, <span class="math-var">A<sub>t</sub></span> = <span class="math-var">a</span>]</div>
              <div class="formula-cont"><span class="math-op">=</span> max<sub><span class="math-var">a</span></sub> ∑<sub><span class="math-var">s′, r</span></sub> <span class="math-var">p</span>(<span class="math-var">s′, r</span> | <span class="math-var">s, a</span>) [<span class="math-var">r</span> + <span class="math-var">γ V*</span>(<span class="math-var">s′</span>)]</div>
            </div>
            <div class="formula-eq-group">
              <div><span class="math-var">Q*</span>(<span class="math-var">s, a</span>) <span class="math-op">=</span> 𝔼[<span class="math-var">R<sub>t+1</sub></span> + <span class="math-var">γ</span> max<sub><span class="math-var">a′</span></sub> <span class="math-var">Q*</span>(<span class="math-var">S<sub>t+1</sub>, a′</span>) | <span class="math-var">S<sub>t</sub></span> = <span class="math-var">s</span>, <span class="math-var">A<sub>t</sub></span> = <span class="math-var">a</span>]</div>
              <div class="formula-cont"><span class="math-op">=</span> ∑<sub><span class="math-var">s′, r</span></sub> <span class="math-var">p</span>(<span class="math-var">s′, r</span> | <span class="math-var">s, a</span>) [<span class="math-var">r</span> + <span class="math-var">γ</span> max<sub><span class="math-var">a′</span></sub> <span class="math-var">Q*</span>(<span class="math-var">s′, a′</span>)]</div>
            </div>
          </div>
        `
  },
  {
    id: 10,
    section: `Q-Learning`,
    shortTitle: `Q-learning step`,
    kicker: `Basics · 10 / 12`,
    title: `Q-learning: learn from one observed step`,
    lead: `Q-learning is a model-free, off-policy temporal-difference (TD) algorithm that learns the optimal action-value function Q* directly from experience.`,
    bullets: [
      `<strong>Core idea (off-policy TD control):</strong> The learned action-value function <span class="math-var">Q</span> directly approximates <span class="math-var">Q*</span>, <strong>independent of the policy being followed</strong> to generate transitions.`,
      `<strong>Bootstrapping from one step:</strong> Instead of waiting until episode termination for the full return <span class="math-var">G<sub>t</sub></span>, Q-learning updates <span class="math-var">Q</span>(<span class="math-var">S<sub>t</sub>, A<sub>t</sub></span>) immediately toward the one-step <strong>TD target</strong> <span class="math-var">R<sub>t+1</sub></span> + <span class="math-var">γ</span> max<sub><span class="math-var">a</span></sub> <span class="math-var">Q</span>(<span class="math-var">S<sub>t+1</sub>, a</span>) (with max<sub><span class="math-var">a</span></sub> <span class="math-var">Q</span>(<span class="math-var">S<sub>t+1</sub>, a</span>) = 0 if <span class="math-var">S<sub>t+1</sub></span> is terminal).`,
      `<strong>TD error &amp; incremental step:</strong> The difference <span class="math-var">δ<sub>t</sub></span> = <span class="math-var">R<sub>t+1</sub></span> + <span class="math-var">γ</span> max<sub><span class="math-var">a</span></sub> <span class="math-var">Q</span>(<span class="math-var">S<sub>t+1</sub>, a</span>) − <span class="math-var">Q</span>(<span class="math-var">S<sub>t</sub>, A<sub>t</sub></span>) measures the error against the current estimate, and <span class="math-var">α</span> moves <span class="math-var">Q</span>(<span class="math-var">S<sub>t</sub>, A<sub>t</sub></span>) incrementally toward the target.`,
      `<strong>Convergence intuition:</strong> The policy still determines which state–action pairs are visited, yet as long as all pairs continue to be updated, the greedy max<sub><span class="math-var">a</span></sub> target drives <span class="math-var">Q</span> toward <span class="math-var">Q*</span>.`
    ],
    formulaLabel: `Q-Learning Update Rule (Off-Policy TD Control)`,
    formulaBlocks: [
      {
        tex: String.raw`Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha\,\Big[\,R_{t+1} + \gamma \max_{a} Q(S_{t+1}, a) - Q(S_t, A_t)\,\Big]`
      }
    ],
    formulaHtml: `
          <span class="math-var">Q</span>(<span class="math-var">S<sub>t</sub>, A<sub>t</sub></span>)
          <span class="math-op">←</span>
          <span class="math-var">Q</span>(<span class="math-var">S<sub>t</sub>, A<sub>t</sub></span>) + <span class="math-var">α</span>
          [<span class="math-var">R<sub>t+1</sub></span> + <span class="math-var">γ</span> max<sub><span class="math-var">a</span></sub> <span class="math-var">Q</span>(<span class="math-var">S<sub>t+1</sub>, a</span>) − <span class="math-var">Q</span>(<span class="math-var">S<sub>t</sub>, A<sub>t</sub></span>)]
        `
  },
  {
    id: 11,
    section: `Q-Learning`,
    shortTitle: `Exploration & α, γ, ε`,
    kicker: `Basics · 11 / 12`,
    title: `Exploration and the settings α, γ, ε`,
    lead: `Effective learning balances exploring uncertain actions with exploiting known rewards—while separating algorithm tuning from the problem objective.`,
    bullets: [
      `<strong>ε-greedy exploration:</strong> At each step, choose a random action with probability <span class="math-var">ε</span>, or a greedy action arg max<sub><span class="math-var">a</span></sub> <span class="math-var">Q</span>(<span class="math-var">S<sub>t</sub>, a</span>) with probability 1 − <span class="math-var">ε</span>.`,
      `<strong>Algorithm hyperparameters (α, ε):</strong> Learning rate <span class="math-var">α</span> controls update speed; <span class="math-var">ε</span> controls exploration during training.`,
      `<strong>Problem discount factor (γ):</strong> Unlike <span class="math-var">α</span> and <span class="math-var">ε</span>, <span class="math-var">γ</span> defines the <strong>decision objective itself</strong> (how valuable future returns are)—changing <span class="math-var">γ</span> changes the optimal policy <span class="math-var">π*</span>.`
    ],
    formulaLabel: `ε-Greedy Action Selection Rule`,
    formulaBlocks: [
      {
        tex: String.raw`A_t = \begin{cases}
\text{random action uniformly from } \mathcal{A}(S_t), & \text{with probability } \varepsilon \\[4pt]
\arg\max_{a}\, Q(S_t, a), & \text{with probability } 1 - \varepsilon
\end{cases}`
      }
    ],
    formulaHtml: `
          <span class="math-var">A<sub>t</sub></span> <span class="math-op">=</span>
          <span class="math-cases">
            <span>random action uniformly from 𝓐(<span class="math-var">S<sub>t</sub></span>)</span>
            <span class="math-case-cond">with probability <span class="math-var">ε</span></span>
            <span>arg max<sub><span class="math-var">a</span></sub> <span class="math-var">Q</span>(<span class="math-var">S<sub>t</sub></span>, <span class="math-var">a</span>)</span>
            <span class="math-case-cond">with probability 1 − <span class="math-var">ε</span></span>
          </span>
        `,
    extraParams: true
  },
  {
    id: 12,
    section: `DP vs. RL`,
    shortTitle: `DP vs. RL`,
    kicker: `Basics · 12 / 12`,
    title: `Dynamic Programming vs. Reinforcement Learning`,
    lead: `Both Dynamic Programming and Reinforcement Learning turn the Bellman equations into update rules, differing in whether the model p(s′, r | s, a) is known.`,
    bullets: [
      `<strong>Dynamic Programming (known model):</strong> When <span class="math-var">p</span>(<span class="math-var">s′, r</span> | <span class="math-var">s, a</span>) is known, the Bellman optimality equation becomes a <strong>recursive update rule</strong>—for example, <strong>Value Iteration</strong>—that repeatedly updates value estimates across all states.`,
      `<strong>Why recursive Bellman updates work:</strong> By the <strong>Banach fixed-point theorem</strong>, because the Bellman optimality operator is a <span class="math-var">γ</span>-contraction in the max-norm, repeated updates shrink the error ‖<span class="math-var">V<sub>k</sub></span> − <span class="math-var">V*</span>‖<sub>∞</sub> at every step and converge from any initialization to the unique fixed point <span class="math-var">V*</span> (and <span class="math-var">Q*</span>).`,
      `<strong>Reinforcement Learning (unknown model):</strong> When <span class="math-var">p</span>(<span class="math-var">s′, r</span> | <span class="math-var">s, a</span>) is unknown, we cannot compute the expectation sum directly; RL preserves the same Bellman update logic but learns incrementally from experienced transitions (<span class="math-var">S<sub>t</sub>, A<sub>t</sub>, R<sub>t+1</sub>, S<sub>t+1</sub></span>).`
    ],
    formulaLabel: `Recursive DP Update (Value Iteration) vs. Model-Free RL Update`,
    formulaBlocks: [
      {
        tag: `DP · Value Iteration`,
        tex: String.raw`V_{k+1}(s) = \max_{a} \sum_{s',\, r} p(s', r \mid s, a)\,\big[\,r + \gamma V_k(s')\,\big]`
      },
      {
        tag: `RL · Q-Learning`,
        tex: String.raw`Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha\,\Big[\,R_{t+1} + \gamma \max_{a} Q(S_{t+1}, a) - Q(S_t, A_t)\,\Big]`
      }
    ],
    formulaHtml: `
          <div class="formula-stack">
            <div><span class="formula-tag">DP</span> <span class="math-var">V<sub>k+1</sub></span>(<span class="math-var">s</span>) <span class="math-op">=</span> max<sub><span class="math-var">a</span></sub> ∑<sub><span class="math-var">s′, r</span></sub> <span class="math-var">p</span>(<span class="math-var">s′, r</span> | <span class="math-var">s, a</span>) [<span class="math-var">r</span> + <span class="math-var">γ V<sub>k</sub></span>(<span class="math-var">s′</span>)]</div>
            <div><span class="formula-tag">RL</span> <span class="math-var">Q</span>(<span class="math-var">S<sub>t</sub>, A<sub>t</sub></span>) <span class="math-op">←</span> <span class="math-var">Q</span>(<span class="math-var">S<sub>t</sub>, A<sub>t</sub></span>) + <span class="math-var">α</span> [<span class="math-var">R<sub>t+1</sub></span> + <span class="math-var">γ</span> max<sub><span class="math-var">a</span></sub> <span class="math-var">Q</span>(<span class="math-var">S<sub>t+1</sub>, a</span>) − <span class="math-var">Q</span>(<span class="math-var">S<sub>t</sub>, A<sub>t</sub></span>)]</div>
          </div>
        `,
    extraCompare: true
  },
  {
    id: 13,
    section: `DP vs. RL`,
    shortTitle: `1-step DP vs. RL`,
    kicker: `Basics · 13 / 13`,
    title: `One update step: Value Iteration vs. Q-learning`,
    lead: `Comparing a single update at the same state s shows how known transition probabilities allow DP to jump straight to the optimal backup, while RL updates one action incrementally from a single observed transition.`,
    bullets: [
      `<strong>Same starting estimates at state <span class="math-var">s</span>:</strong> Both methods begin from the exact same current value table <span class="math-var">V</span><sub>old</sub> (with <span class="math-var">Q</span><sub>old</sub>(<span class="math-var">s, a</span>) = <span class="math-var">V</span><sub>old</sub>(<span class="math-var">s</span>))—only their access to <span class="math-var">p</span>(<span class="math-var">s′, r</span> | <span class="math-var">s, a</span>) differs.`,
      `<strong>Value Iteration (DP) — 1 full-model backup:</strong> Uses the known transition probabilities <span class="math-var">p</span>(<span class="math-var">s′, r</span> | <span class="math-var">s, a</span>) and rewards <span class="math-var">r</span> across <strong>all 4 actions</strong> <span class="math-var">a</span> ∈ 𝓐(<span class="math-var">s</span>), averages over all possible outcomes, and replaces <span class="math-var">V</span>(<span class="math-var">s</span>) directly with the maximum.`,
      `<strong>Q-learning (RL) — 1 observed step:</strong> Has <strong>no</strong> model <span class="math-var">p</span>(<span class="math-var">s′, r</span> | <span class="math-var">s, a</span>); the agent tries <strong>one</strong> action <span class="math-var">A<sub>t</sub></span>, observes <strong>one</strong> realized pair (<span class="math-var">R<sub>t+1</sub>, S<sub>t+1</sub></span>), leaves the other 3 actions untouched, and nudges only <span class="math-var">Q</span>(<span class="math-var">S<sub>t</sub>, A<sub>t</sub></span>) by <span class="math-var">α</span>.`
    ],
    formulaLabel: `Single-Step Update Comparison at State s`,
    formulaBlocks: [
      {
        tag: `DP · 1 Value Iteration Step (Known Model)`,
        tex: String.raw`V_{\text{new}}(s) = \max_{a \in \mathcal{A}(s)} \sum_{s',\, r} p(s', r \mid s, a)\,\big[\,r + \gamma V_{\text{old}}(s')\,\big]`
      },
      {
        tag: `RL · 1 Q-Learning Step (Single Observed Transition)`,
        tex: String.raw`Q_{\text{new}}(s, a) = Q_{\text{old}}(s, a) + \alpha\,\Big[\,r + \gamma \max_{a'} Q_{\text{old}}(s', a') - Q_{\text{old}}(s, a)\,\Big]`
      }
    ],
    formulaHtml: `
          <div class="formula-stack">
            <div><span class="formula-tag">DP</span> <span class="math-var">V</span><sub>new</sub>(<span class="math-var">s</span>) = max<sub><span class="math-var">a</span></sub> ∑<sub><span class="math-var">s′, r</span></sub> <span class="math-var">p</span>(<span class="math-var">s′, r</span> | <span class="math-var">s, a</span>)[<span class="math-var">r</span> + <span class="math-var">γ V</span><sub>old</sub>(<span class="math-var">s′</span>)]</div>
            <div><span class="formula-tag">RL</span> <span class="math-var">Q</span><sub>new</sub>(<span class="math-var">s, a</span>) = <span class="math-var">Q</span><sub>old</sub>(<span class="math-var">s, a</span>) + <span class="math-var">α</span>[<span class="math-var">r</span> + <span class="math-var">γ</span> max<sub><span class="math-var">a′</span></sub> <span class="math-var">Q</span><sub>old</sub>(<span class="math-var">s′, a′</span>) − <span class="math-var">Q</span><sub>old</sub>(<span class="math-var">s, a</span>)]</div>
          </div>
        `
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

function renderFormulaContent(slide) {
  if (slide.formulaBlocks && typeof window.katex !== `undefined`) {
    const hasTags = slide.formulaBlocks.some(b => Boolean(b.tag));
    if (hasTags || slide.formulaBlocks.length > 1) {
      return `<div class="formula-stack">${slide.formulaBlocks.map(b => {
        const rendered = window.katex.renderToString(b.tex, { displayMode: true, throwOnError: false });
        return `<div class="formula-subcard">
              ${b.tag ? `<div class="formula-subcard-head">${b.tag}</div>` : ``}
              <div class="formula-katex">${rendered}</div>
            </div>`;
      }).join(``)}</div>`;
    }
    const rendered = window.katex.renderToString(slide.formulaBlocks[0].tex, { displayMode: true, throwOnError: false });
    return `<div class="formula-katex centered">${rendered}</div>`;
  }
  return slide.formulaHtml;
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
                <li>Applies Bellman equations recursively (e.g., Value Iteration)</li>
                <li>Banach fixed-point theorem guarantees convergence to <em>V*</em> and <em>Q*</em></li>
              </ul>
            </div>
            <div class="compare-card highlight">
              <h3>Reinforcement Learning</h3>
              <ul>
                <li>Model-free: no transition table <em>p</em>(<em>s′, r</em> | <em>s, a</em>) required</li>
                <li>Learns incrementally from experienced steps (<em>S<sub>t</sub>, A<sub>t</sub>, R<sub>t+1</sub>, S<sub>t+1</sub></em>)</li>
                <li>Applies the same Bellman logic through trial and error</li>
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

  const bulletsHtml = `
        <ul class="bullet-list">
          ${slide.bullets.map(b => `<li>${b}</li>`).join(``)}
        </ul>
      `;

  const formulaBoxHtml = `
        <div class="formula-box">
          <div class="formula-label">
            <span>${slide.formulaLabel}</span>
          </div>
          <div class="formula-expr">${renderFormulaContent(slide)}</div>
        </div>
      `;

  container.innerHTML = `
        <p class="slide-kicker">Basics · ${slide.id} / ${SLIDES.length}</p>
        <h2 class="slide-title">${slide.title}</h2>
        <p class="slide-lead">${slide.lead}</p>
        ${slide.formulaFirst ? `${formulaBoxHtml}${bulletsHtml}` : `${bulletsHtml}${formulaBoxHtml}`}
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
  if (slideNum === 13) {
    if (!isTerminal(s)) {
      appState.cmpState = s;
      appState.cmpSampledOutcome = null;
    }
    renderRightColumn(SLIDES[appState.slideIndex]);
    return;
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

function setBellmanExpMode(mode) {
  appState.bellmanExpMode = mode;
  renderRightColumn(SLIDES[appState.slideIndex]);
}

function setOptViewMode(mode) {
  appState.optViewMode = mode;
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
  appState.viPrevQ = appState.viQ;
  appState.viQ = nextQ;
  appState.viK += 1;
  appState.dpSweeps += 1;
  renderRightColumn(SLIDES[appState.slideIndex]);
}

function convergeValueIteration() {
  appState.viPrevQ = appState.viQ;
  appState.viQ = solveOptimalQ(appState.gamma, appState.slipProb);
  appState.viK = 40;
  appState.dpSweeps += 1;
  renderRightColumn(SLIDES[appState.slideIndex]);
}

function resetValueIteration() {
  appState.viQ = createZeroQTable();
  appState.viPrevQ = createZeroQTable();
  appState.viK = 0;
  appState.dpSweeps = 0;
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

function setCmpAction(a) {
  appState.cmpAction = a;
  appState.cmpSampledOutcome = null;
  renderRightColumn(SLIDES[appState.slideIndex]);
}

function setCmpStochastic(isStoch) {
  appState.cmpStochastic = Boolean(isStoch);
  appState.cmpSampledOutcome = null;
  renderRightColumn(SLIDES[appState.slideIndex]);
}

function resampleCmpOutcome() {
  const slip = appState.cmpStochastic ? 0.2 : 0.0;
  appState.cmpSampledOutcome = sampleTransition(appState.cmpState, appState.cmpAction, slip);
  renderRightColumn(SLIDES[appState.slideIndex]);
}

// =========================================================================
// RIGHT COLUMN RENDERER PER SLIDE
// =========================================================================
function renderRightColumn(slide) {
  const panel = document.getElementById(`grid-panel`);
  if (!panel) return;
  const n = slide.id;
  panel.classList.toggle(`compact-panel`, n === 11);
  requestAnimationFrame(fitSlideColumns);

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
      cellRenderer: (cellIdx) => `<span class="cell-center" style="color:var(--on-surface-variant);">${validNeighbors.has(cellIdx) ? `reach` : ``}</span>`
    });
    panel.innerHTML = `
          <div class="grid-panel-head">
            <div>
              <p class="grid-panel-kicker">Grid World Example · 5×5 Board</p>
              <h3 class="grid-panel-title">State Space 𝓢 &amp; Action Space 𝓐(s)</h3>
            </div>
            <span class="chip info">Selected: ${stateName(s)}</span>
          </div>
          <div class="grid-board-wrap">
            ${gridHtml}
            ${gridLegendHtml()}
          </div>
          <div class="readout-box">
            <dl class="spec-list">
              <dt>State space 𝓢</dt>
              <dd>22 accessible cells (<span class="math-mono">s0</span>–<span class="math-mono">s24</span>, excluding walls <span class="math-mono">s7, s12, s17</span>); start <span class="math-mono">s20</span>, goal <span class="math-mono">s4</span>, loss <span class="math-mono">s14</span>.</dd>
              <dt>Action space 𝓐(s)</dt>
              <dd>4 moves <span class="math-mono">{↑, →, ↓, ←}</span>; moving into a wall or border leaves the agent in <span class="math-var">s</span>.</dd>
              <dt>Markov property</dt>
              <dd>Knowing the current cell <span class="math-mono">${stateName(s)}</span> and move <span class="math-var">a</span> completely determines the next cell and reward—past path history adds nothing.</dd>
            </dl>
            <div class="readout-grid" style="border-top:1px solid var(--outline-variant); padding-top:0.4rem;">
              <div class="readout-cell"><small>Selected s</small><strong>${stateName(s)}</strong></div>
              <div class="readout-cell"><small>Row, Col</small><strong>(${Math.floor(s / 5)}, ${s % 5})</strong></div>
              <div class="readout-cell"><small>Actions 𝓐(s)</small><strong>{↑, →, ↓, ←}</strong></div>
              <div class="readout-cell"><small>Reachable</small><strong>${validNeighbors.size} cells</strong></div>
            </div>
          </div>
        `;
    return;
  }

  // SLIDE 4: Transitions and Rewards
  if (n === 4) {
    const s = isAccessible(appState.selectedState) && !isTerminal(appState.selectedState) ? appState.selectedState : 15;
    const a = appState.selectedAction;
    const dist = getTransitionDist(s, a, 0);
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
          return `<span class="cell-center" style="color:var(--on-surface);">${probLabelMap.get(cellIdx)}</span>`;
        }
        return ``;
      }
    });

    const outcome = dist[0];
    const distText = `p(${stateName(outcome.next)}, ${outcome.reward >= 0 ? `+` : ``}${outcome.reward.toFixed(2)} | ${stateName(s)}, ${ACTIONS[a].arrow}) = ${outcome.prob.toFixed(2)}`;

    panel.innerHTML = `
          <div class="grid-panel-head">
            <div>
              <p class="grid-panel-kicker">Grid World Example · 5×5 Board</p>
              <h3 class="grid-panel-title">Grid World Transitions &amp; Rewards</h3>
            </div>
            <span class="chip info">From ${stateName(s)}</span>
          </div>
          <div class="grid-toolbar">
            <span style="font-size:0.84rem; font-weight:600;">Test action from ${stateName(s)}:</span>
            <div class="dpad">
              ${ACTIONS.map(act => `<button type="button" class="btn ${a === act.id ? `primary` : ``}" onclick="setSelectedAction(${act.id})">${act.arrow}</button>`).join(``)}
            </div>
          </div>
          <div class="grid-board-wrap">
            ${gridHtml}
            ${gridLegendHtml([`<span class="legend-item"><i class="swatch goal"></i> Next state s′</span>`])}
          </div>
          <div class="readout-box">
            <div style="font-family:var(--font-mono); font-size:0.82rem; font-weight:600; color:var(--secondary);">${distText}</div>
            <dl class="spec-list" style="border-top:1px solid var(--outline-variant); padding-top:0.4rem;">
              <dt>Transitions</dt>
              <dd>Deterministic moves in the chosen direction (<span class="math-mono">p = 1.00</span>); walls and outer edges keep the agent in <span class="math-var">s</span>.</dd>
              <dt>Rewards 𝓡</dt>
              <dd><span class="math-mono">+1</span> entering goal <span class="math-mono">s4</span> (ends episode), <span class="math-mono">−1</span> entering trap <span class="math-mono">s14</span> (ends episode), <span class="math-mono">−0.04</span> on any other step.</dd>
              <dt>DP vs. RL</dt>
              <dd>Knowing this complete rule table allows exact planning via DP; without it, a model-free RL agent learns from observed transitions.</dd>
            </dl>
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
                <span class="q-quad u ${probs[0] === maxP ? `best` : ``}">${Math.round(probs[0] * 100)}%</span>
                <span class="q-quad r ${probs[1] === maxP ? `best` : ``}">${Math.round(probs[1] * 100)}%</span>
                <span class="q-quad d ${probs[2] === maxP ? `best` : ``}">${Math.round(probs[2] * 100)}%</span>
                <span class="q-quad l ${probs[3] === maxP ? `best` : ``}">${Math.round(probs[3] * 100)}%</span>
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
          return `<span class="cell-center">${evalRes.V[cellIdx].toFixed(2)}</span>`;
        } else {
          const qRow = evalRes.Q[cellIdx];
          const maxQ = Math.max(...qRow);
          return `<div class="q-quads">
                <span class="q-quad u ${Math.abs(qRow[0] - maxQ) < 1e-6 ? `best` : ``}">${qRow[0].toFixed(2)}</span>
                <span class="q-quad r ${Math.abs(qRow[1] - maxQ) < 1e-6 ? `best` : ``}">${qRow[1].toFixed(2)}</span>
                <span class="q-quad d ${Math.abs(qRow[2] - maxQ) < 1e-6 ? `best` : ``}">${qRow[2].toFixed(2)}</span>
                <span class="q-quad l ${Math.abs(qRow[3] - maxQ) < 1e-6 ? `best` : ``}">${qRow[3].toFixed(2)}</span>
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
            <span class="chip info">Policy π: ε-Greedy (80% optimal, 20% random)</span>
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

  // SLIDE 8: Bellman Expectation Equations (V^π and Q^π)
  if (n === 8) {
    const evalRes = evaluatePolicy(appState.gamma, appState.slipProb, appState.evalPolicyKind);
    const sSel = isAccessible(appState.selectedState) && !isTerminal(appState.selectedState) ? appState.selectedState : 3;
    const isV = appState.bellmanExpMode === `V`;
    const piProbs = getPolicyProbs(sSel, appState.evalPolicyKind, evalRes.optQ);
    const neighbors = new Set();
    for (let a = 0; a < 4; a++) {
      for (const t of getTransitionDist(sSel, a, appState.slipProb)) neighbors.add(t.next);
    }

    const gridHtml = buildGridHtml({
      selectedState: sSel,
      pathSet: neighbors,
      heatFn: (s) => heatClassForValue(evalRes.V[s]),
      cellRenderer: (cellIdx) => {
        if (isV) {
          return `<span class="cell-center">${evalRes.V[cellIdx].toFixed(2)}</span>`;
        } else {
          const qRow = evalRes.Q[cellIdx];
          const maxQ = Math.max(...qRow);
          return `<div class="q-quads">
                <span class="q-quad u ${Math.abs(qRow[0] - maxQ) < 1e-6 ? `best` : ``}">${qRow[0].toFixed(2)}</span>
                <span class="q-quad r ${Math.abs(qRow[1] - maxQ) < 1e-6 ? `best` : ``}">${qRow[1].toFixed(2)}</span>
                <span class="q-quad d ${Math.abs(qRow[2] - maxQ) < 1e-6 ? `best` : ``}">${qRow[2].toFixed(2)}</span>
                <span class="q-quad l ${Math.abs(qRow[3] - maxQ) < 1e-6 ? `best` : ``}">${qRow[3].toFixed(2)}</span>
              </div>`;
        }
      }
    });

    const aSel = appState.selectedAction;
    const vTerms = ACTIONS.map((act, a) => `${piProbs[a].toFixed(2)}×(${evalRes.Q[sSel][a].toFixed(2)})`).join(` + `);
    const qStep = stepDeterministic(sSel, aSel);
    const nextV = isTerminal(qStep.next) ? 0 : evalRes.V[qStep.next];

    panel.innerHTML = `
          <div class="grid-panel-head">
            <div>
              <p class="grid-panel-kicker">Interactive 5×5 Grid World</p>
              <h3 class="grid-panel-title">${isV ? `Bellman Expectation Check for V<sup>π</sup>(s)` : `Bellman Expectation Check for Q<sup>π</sup>(s, a)`}</h3>
            </div>
            <div class="seg-group" role="group" aria-label="Bellman expectation view">
              <button type="button" class="btn ${isV ? `active-seg` : ``}" onclick="setBellmanExpMode('V')">V<sup>π</sup>(s)</button>
              <button type="button" class="btn ${!isV ? `active-seg` : ``}" onclick="setBellmanExpMode('Q')">Q<sup>π</sup>(s,a)</button>
            </div>
          </div>
          <div class="grid-toolbar">
            <span class="chip info">Policy π: ε-Greedy (80% optimal, 20% random)</span>
            ${!isV ? `<div class="dpad">${ACTIONS.map(act => `<button type="button" class="btn ${aSel === act.id ? `primary` : ``}" onclick="setSelectedAction(${act.id})">${act.arrow}</button>`).join(``)}</div>` : ``}
          </div>
          <div class="grid-board-wrap">
            ${gridHtml}
            ${gridLegendHtml()}
          </div>
          <div class="readout-box">
            ${isV
        ? `<div style="font-size:0.84rem; font-weight:700; color:var(--secondary);">
                   At ${stateName(sSel)} (outlined cells = successor states s′):
                 </div>
                 <div style="font-family:var(--font-mono); font-size:0.78rem; color:var(--on-surface);">
                   V<sup>π</sup>(${stateName(sSel)}) = ${vTerms} = <strong>${evalRes.V[sSel].toFixed(3)}</strong>
                 </div>`
        : `<div style="font-size:0.84rem; font-weight:700; color:var(--secondary);">
                   At (${stateName(sSel)}, ${ACTIONS[aSel].arrow}) → ${stateName(qStep.next)}:
                 </div>
                 <div style="font-family:var(--font-mono); font-size:0.78rem; color:var(--on-surface);">
                   Q<sup>π</sup>(${stateName(sSel)}, ${ACTIONS[aSel].arrow}) = ${qStep.reward >= 0 ? `+` : ``}${qStep.reward.toFixed(2)} + ${appState.gamma.toFixed(2)} × V<sup>π</sup>(${stateName(qStep.next)}) [${nextV.toFixed(3)}] = <strong>${evalRes.Q[sSel][aSel].toFixed(3)}</strong>
                 </div>`
      }
          </div>
        `;
    return;
  }

  // SLIDE 9: Bellman Optimality Equations (V* and Q* and their relations)
  if (n === 9) {
    const optQ = solveOptimalQ(appState.gamma, appState.slipProb);
    const sSel = isAccessible(appState.selectedState) && !isTerminal(appState.selectedState) ? appState.selectedState : 2;
    const isV = appState.optViewMode === `V`;

    const gridHtml = buildGridHtml({
      selectedState: sSel,
      heatFn: (s) => heatClassForValue(Math.max(...optQ[s])),
      cellRenderer: (cellIdx) => {
        const qRow = optQ[cellIdx];
        const maxQ = Math.max(...qRow);
        if (isV) {
          const ba = deterministicBestAction(qRow);
          return `<span class="cell-center">${ACTIONS[ba].arrow} ${maxQ.toFixed(2)}</span>`;
        } else {
          return `<div class="q-quads">
                <span class="q-quad u ${Math.abs(qRow[0] - maxQ) < 1e-6 ? `best` : ``}">${qRow[0].toFixed(2)}</span>
                <span class="q-quad r ${Math.abs(qRow[1] - maxQ) < 1e-6 ? `best` : ``}">${qRow[1].toFixed(2)}</span>
                <span class="q-quad d ${Math.abs(qRow[2] - maxQ) < 1e-6 ? `best` : ``}">${qRow[2].toFixed(2)}</span>
                <span class="q-quad l ${Math.abs(qRow[3] - maxQ) < 1e-6 ? `best` : ``}">${qRow[3].toFixed(2)}</span>
              </div>`;
        }
      }
    });

    const qSel = optQ[sSel];
    const vStar = Math.max(...qSel);
    const bestActs = ACTIONS.filter((act, idx) => Math.abs(qSel[idx] - vStar) < 1e-6);
    const bestActsLabel = bestActs.map(act => `${act.arrow} ${act.label}`).join(` / `);
    const primaryBest = bestActs[0];
    const bestStep = stepDeterministic(sSel, primaryBest.id);
    const bestNextV = isTerminal(bestStep.next) ? 0 : Math.max(...optQ[bestStep.next]);

    panel.innerHTML = `
          <div class="grid-panel-head">
            <div>
              <p class="grid-panel-kicker">Interactive 5×5 Grid World</p>
              <h3 class="grid-panel-title">${isV ? `Optimal Values V*(s) &amp; Policy π*(s)` : `Optimal Action Values Q*(s, a)`}</h3>
            </div>
            <div class="seg-group" role="group" aria-label="Optimal value view">
              <button type="button" class="btn ${isV ? `active-seg` : ``}" onclick="setOptViewMode('V')">V*(s) &amp; π*</button>
              <button type="button" class="btn ${!isV ? `active-seg` : ``}" onclick="setOptViewMode('Q')">Q*(s,a)</button>
            </div>
          </div>
          <div class="grid-board-wrap">
            ${gridHtml}
            ${gridLegendHtml()}
          </div>
          <div class="readout-box">
            <div style="font-size:0.84rem;">
              <strong>At ${stateName(sSel)}:</strong>
              <span class="math-mono">V*(${stateName(sSel)}) = ${vStar.toFixed(3)}</span> ·
              <span class="math-mono">π*(${stateName(sSel)}) ∈ {${bestActsLabel}}</span>
            </div>
            <div style="font-family:var(--font-mono); font-size:0.78rem; color:var(--secondary); border-top:1px solid var(--outline-variant); padding-top:0.35rem;">
              Bellman optimality check (${primaryBest.arrow} → ${stateName(bestStep.next)}):
              ${bestStep.reward >= 0 ? `+` : ``}${bestStep.reward.toFixed(2)} + ${appState.gamma.toFixed(2)} × V*(${stateName(bestStep.next)}) [${bestNextV.toFixed(3)}] = <strong>${vStar.toFixed(3)}</strong>
            </div>
            <div class="readout-grid" style="border-top:1px solid var(--outline-variant); padding-top:0.35rem;">
              ${ACTIONS.map((act, i) => `<div class="readout-cell"><small>Q*(${stateName(sSel)}, ${act.arrow})</small><strong>${qSel[i].toFixed(3)}</strong></div>`).join(``)}
            </div>
          </div>
        `;
    return;
  }

  // SLIDE 10: Q-Learning (learn from one observed step)
  if (n === 10) {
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
              <span class="q-quad u ${!allZero && Math.abs(qRow[0] - maxQ) < 1e-6 ? `best` : ``}">${qRow[0].toFixed(2)}</span>
              <span class="q-quad r ${!allZero && Math.abs(qRow[1] - maxQ) < 1e-6 ? `best` : ``}">${qRow[1].toFixed(2)}</span>
              <span class="q-quad d ${!allZero && Math.abs(qRow[2] - maxQ) < 1e-6 ? `best` : ``}">${qRow[2].toFixed(2)}</span>
              <span class="q-quad l ${!allZero && Math.abs(qRow[3] - maxQ) < 1e-6 ? `best` : ``}">${qRow[3].toFixed(2)}</span>
            </div>`;
      }
    });

    const updateDetail = lu
      ? `<div style="font-size:0.83rem; font-weight:700; color:${lu.terminalNext ? `var(--secondary)` : `var(--primary)`};">
               (S<sub>t</sub>, A<sub>t</sub>, R<sub>t+1</sub>, S<sub>t+1</sub>) = (${stateName(lu.s)}, ${ACTIONS[lu.a].arrow}, ${lu.r >= 0 ? `+` : ``}${lu.r.toFixed(2)}, ${stateName(lu.sNext)})
               ${lu.terminalNext ? ` — Terminal S<sub>t+1</sub> (max<sub>a</sub> Q(S<sub>t+1</sub>, a) = 0)` : ``}
             </div>
             <div style="font-family:var(--font-mono); font-size:0.78rem; color:var(--on-surface);">
               Target = ${lu.r.toFixed(2)} + ${appState.gamma.toFixed(2)}×${lu.nextMax.toFixed(3)} = ${lu.tdTarget.toFixed(3)} &nbsp;|&nbsp;
               δ<sub>t</sub> = ${lu.tdError.toFixed(3)} &nbsp;|&nbsp;
               Q<sub>new</sub>(${stateName(lu.s)}, ${ACTIONS[lu.a].arrow}) = ${lu.newQ.toFixed(3)}
             </div>`
      : `<div style="font-size:0.84rem; color:var(--on-surface-variant);">
               Click <strong>Step Once</strong> or <strong>Run 1 Episode</strong> to observe a live (S<sub>t</sub>, A<sub>t</sub>, R<sub>t+1</sub>, S<sub>t+1</sub>) transition and watch its TD target, TD error δ<sub>t</sub>, and Q-value update.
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

  // SLIDE 11: Exploration and the settings alpha, gamma, epsilon
  if (n === 11) {
    const gridHtml = buildGridHtml({
      heatFn: (s) => heatClassForValue(Math.max(...appState.qlQ[s])),
      cellRenderer: (cellIdx) => {
        const qRow = appState.qlQ[cellIdx];
        const allZero = qRow.every(x => Math.abs(x) < 1e-9);
        if (allZero) return `<span class="cell-center" style="color:var(--on-surface-variant);">0.00</span>`;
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
          <div class="slider-group inline-3">
            <div class="slider-item">
              <label for="s11-alpha">α (rate) <output>${appState.alpha.toFixed(2)}</output></label>
              <input id="s11-alpha" type="range" min="0.05" max="1.00" step="0.05" value="${appState.alpha}" oninput="setAlphaFromSlider(this.value)">
            </div>
            <div class="slider-item">
              <label for="s11-epsilon">ε (explore) <output>${appState.epsilon.toFixed(2)}</output></label>
              <input id="s11-epsilon" type="range" min="0.00" max="1.00" step="0.05" value="${appState.epsilon}" oninput="setEpsilonFromSlider(this.value)">
            </div>
            <div class="slider-item">
              <label for="s11-gamma">γ (discount) <output>${appState.gamma.toFixed(2)}</output></label>
              <input id="s11-gamma" type="range" min="0.10" max="0.99" step="0.01" value="${appState.gamma}" oninput="setGammaFromSlider(this.value)">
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
    return;
  }

  // SLIDE 12: Dynamic Programming vs. Reinforcement Learning
  if (n === 12) {
    const showDP = appState.dpVsRlMode === `dp`;
    const optQ = solveOptimalQ(appState.gamma, appState.slipProb);
    const sSel = isAccessible(appState.selectedState) && !isTerminal(appState.selectedState) ? appState.selectedState : 2;
    let dpMaxErr = 0;
    for (let s = 0; s < 25; s++) {
      if (!isAccessible(s) || isTerminal(s)) continue;
      const vStar = Math.max(...optQ[s]);
      const vCurr = Math.max(...appState.viQ[s]);
      dpMaxErr = Math.max(dpMaxErr, Math.abs(vCurr - vStar));
    }

    const dpNeighbors = new Set();
    if (showDP) {
      for (let a = 0; a < 4; a++) dpNeighbors.add(stepDeterministic(sSel, a).next);
    }

    const tableToShow = showDP ? appState.viQ : appState.qlQ;
    const gridHtml = buildGridHtml({
      agentPos: showDP ? null : appState.qlAgentPos,
      selectedState: showDP ? sSel : (appState.qlLastUpdate ? appState.qlLastUpdate.s : sSel),
      pathSet: showDP ? dpNeighbors : null,
      heatFn: (s) => heatClassForValue(Math.max(...tableToShow[s])),
      cellRenderer: (cellIdx) => {
        const row = tableToShow[cellIdx];
        const v = Math.max(...row);
        const ba = deterministicBestAction(row);
        const allEqual = row.every(x => Math.abs(x - row[0]) < 1e-9);
        return `<span class="cell-center">${allEqual ? v.toFixed(2) : `${ACTIONS[ba].arrow} ${v.toFixed(2)}`}</span>`;
      }
    });

    // Step-by-step calculation detail (DP Value Iteration vs. RL single step)
    let calcDetailHtml = ``;
    if (showDP) {
      const kPrev = appState.viK === 0 ? 0 : appState.viK - 1;
      const kNext = appState.viK === 0 ? 1 : appState.viK;
      const srcQ = appState.viK === 0 ? appState.viQ : appState.viPrevQ;
      const vBefore = Math.max(...srcQ[sSel]);
      const actionCalcs = ACTIONS.map((act) => {
        const st = stepDeterministic(sSel, act.id);
        const vNextPrev = isTerminal(st.next) ? 0 : Math.max(...srcQ[st.next]);
        const val = st.reward + appState.gamma * vNextPrev;
        return { act, next: st.next, reward: st.reward, vNextPrev, val };
      });
      const maxVal = Math.max(...actionCalcs.map(c => c.val));
      const stateDelta = Math.abs(maxVal - vBefore);
      const isStateFixed = appState.viK > 0 && stateDelta < 1e-6;
      const isGridFixed = appState.viK > 0 && dpMaxErr < 1e-6;
      const headerLine = appState.viK === 0
        ? `Preview next sweep (V<sub>0</sub> → V<sub>1</sub>) at <strong>${stateName(sSel)}</strong> (deterministic p = 1 per action):`
        : `Sweep k = ${kPrev} → ${kNext} at <strong>${stateName(sSel)}</strong> (deterministic p = 1 per action):`;
      const maxList = actionCalcs.map(c => c.val.toFixed(2)).join(`, `);

      calcDetailHtml = `
            <div style="font-size:0.8rem; color:var(--secondary); font-weight:600;">${headerLine}</div>
            <div class="vi-calc-grid">
              ${actionCalcs.map(c => {
                const isBest = Math.abs(c.val - maxVal) < 1e-6;
                const rStr = `${c.reward >= 0 ? `+` : ``}${c.reward.toFixed(2)}`;
                return `<div class="vi-calc-item ${isBest ? `best` : ``}">
                  ${c.act.arrow} ${stateName(c.next)}: ${rStr} + ${appState.gamma.toFixed(2)}×${c.vNextPrev.toFixed(2)} = ${c.val.toFixed(2)}${isBest ? ` ✓` : ``}
                </div>`;
              }).join(``)}
            </div>
            <div style="font-family:var(--font-mono); font-size:0.75rem; color:var(--on-surface); border-top:1px dashed var(--outline-variant); padding-top:0.35rem;">
              V<sub>${kNext}</sub>(${stateName(sSel)}) = max(${maxList}) = <strong>${maxVal.toFixed(2)}</strong>
              &nbsp;|&nbsp; |V<sub>${kNext}</sub> − V<sub>${kPrev}</sub>| = <strong>${stateDelta.toFixed(3)}</strong>
              ${isGridFixed ? ` <span style="color:var(--secondary); font-weight:700;">✓ Fixed point V* reached everywhere</span>` : isStateFixed ? ` <span style="color:var(--secondary); font-weight:700;">✓ Fixed point at ${stateName(sSel)}</span>` : ``}
            </div>
          `;
    } else {
      const lu = appState.qlLastUpdate;
      calcDetailHtml = lu
        ? `<div style="font-size:0.8rem; font-weight:700; color:var(--primary);">
               Last RL step: (${stateName(lu.s)}, ${ACTIONS[lu.a].arrow}, ${lu.r >= 0 ? `+` : ``}${lu.r.toFixed(2)}, ${stateName(lu.sNext)})
             </div>
             <div style="font-family:var(--font-mono); font-size:0.76rem; color:var(--on-surface);">
               Q<sub>new</sub> = ${lu.oldQ.toFixed(2)} + ${appState.alpha.toFixed(2)}×[${lu.r.toFixed(2)} + ${appState.gamma.toFixed(2)}×${lu.nextMax.toFixed(2)} − ${lu.oldQ.toFixed(2)}] = <strong>${lu.newQ.toFixed(3)}</strong>
             </div>`
        : `<div style="font-size:0.8rem; color:var(--on-surface-variant);">
               Click <strong>Run 1 RL Step</strong> to inspect a single observed Q-learning update without using the model.
             </div>`;
    }

    panel.innerHTML = `
          <div class="grid-panel-head">
            <div>
              <p class="grid-panel-kicker">Interactive 5×5 Grid World</p>
              <h3 class="grid-panel-title">${showDP ? `DP: Recursive Value Iteration (k = ${appState.viK})` : `RL: Sampled Q-Learning Updates`}</h3>
            </div>
            <div class="seg-group" role="group" aria-label="Inspect DP or RL">
              <button type="button" class="btn ${showDP ? `active-seg` : ``}" onclick="setDpVsRlMode('dp')">DP Grid</button>
              <button type="button" class="btn ${!showDP ? `active-seg` : ``}" onclick="setDpVsRlMode('rl')">RL Grid</button>
            </div>
          </div>
          <div class="grid-toolbar">
            <button type="button" class="btn" onclick="triggerSingleDPSweep(); setDpVsRlMode('dp');">Run 1 DP Sweep</button>
            <button type="button" class="btn primary" onclick="triggerSingleRLSample(); setDpVsRlMode('rl');">Run 1 RL Step</button>
            <button type="button" class="btn green" onclick="trainQLEpisodes(25); setDpVsRlMode('rl');">Train 25 RL Episodes</button>
            <button type="button" class="btn" onclick="resetValueIteration()">Reset DP</button>
          </div>
          <div class="grid-board-wrap">
            ${gridHtml}
            ${gridLegendHtml()}
          </div>
          <div class="readout-box">
            ${calcDetailHtml}
            <div class="readout-grid" style="border-top:1px solid var(--outline-variant); padding-top:0.35rem;">
              <div class="readout-cell"><small>DP Sweeps (k)</small><strong>${appState.viK}</strong></div>
              <div class="readout-cell"><small>max |V<sub>k</sub> − V*|</small><strong>${dpMaxErr.toFixed(3)}</strong></div>
              <div class="readout-cell"><small>RL Steps</small><strong>${appState.rlSampleCount}</strong></div>
              <div class="readout-cell"><small>RL Episodes</small><strong>${appState.qlEpisodes}</strong></div>
            </div>
          </div>
        `;
    return;
  }

  // SLIDE 13: One Update Step Comparison (Value Iteration vs. Q-Learning)
  if (n === 13) {
    const sSel = isAccessible(appState.cmpState) && !isTerminal(appState.cmpState) ? appState.cmpState : 2;
    const aSel = appState.cmpAction;
    const slip = appState.cmpStochastic ? 0.2 : 0.0;
    const g = appState.gamma;
    const alpha = appState.alpha;
    const vOldS = SNAPSHOT_V[sSel];

    // Evaluate ALL 4 actions via known model p(s', r | s, a) for DP
    const dpActions = ACTIONS.map((act) => {
      const dist = getTransitionDist(sSel, act.id, slip);
      let expectedVal = 0;
      for (const t of dist) {
        const vNext = isTerminal(t.next) ? 0 : SNAPSHOT_V[t.next];
        expectedVal += t.prob * (t.reward + g * vNext);
      }
      return { act, dist, expectedVal };
    });
    const dpMaxVal = Math.max(...dpActions.map(d => d.expectedVal));
    const dpBest = dpActions.find(d => Math.abs(d.expectedVal - dpMaxVal) < 1e-6);

    // Highlight reachable states for the selected action aSel
    const chosenDist = dpActions[aSel].dist;
    const slipMap = new Map();
    for (const item of chosenDist) {
      slipMap.set(item.next, item.role);
    }

    // Single observed transition for RL on action aSel
    if (!appState.cmpSampledOutcome) {
      const intended = chosenDist.find(t => t.role === `intended`) || chosenDist[0];
      appState.cmpSampledOutcome = { next: intended.next, reward: intended.reward };
    }
    const obs = appState.cmpSampledOutcome;
    const obsNextV = isTerminal(obs.next) ? 0 : SNAPSHOT_V[obs.next];
    const rlTarget = obs.reward + g * obsNextV;
    const rlDelta = rlTarget - vOldS;
    const rlNewQ = vOldS + alpha * rlDelta;

    const modelSummary = chosenDist.map(t =>
      `p(${stateName(t.next)}, ${t.reward >= 0 ? `+` : ``}${t.reward.toFixed(2)} | ${stateName(sSel)}, ${ACTIONS[aSel].arrow}) = ${t.prob.toFixed(2)}`
    ).join(` · `);

    const gridHtml = buildGridHtml({
      selectedState: sSel,
      slipMap,
      heatFn: (s) => heatClassForValue(SNAPSHOT_V[s]),
      cellRenderer: (cellIdx) => `<span class="cell-center">${SNAPSHOT_V[cellIdx].toFixed(2)}</span>`
    });

    panel.innerHTML = `
          <div class="grid-panel-head">
            <div>
              <p class="grid-panel-kicker">Single-Step Anatomy · Click Any Cell</p>
              <h3 class="grid-panel-title">1 Update at ${stateName(sSel)} (V<sub>old</sub> = ${vOldS.toFixed(2)}, α = ${alpha.toFixed(2)}, γ = ${g.toFixed(2)})</h3>
            </div>
            <div class="seg-group" role="group" aria-label="Transition model">
              <button type="button" class="btn ${!appState.cmpStochastic ? `active-seg` : ``}" onclick="setCmpStochastic(false)">Deterministic (p=1)</button>
              <button type="button" class="btn ${appState.cmpStochastic ? `active-seg` : ``}" onclick="setCmpStochastic(true)">Stochastic (80/10/10)</button>
            </div>
          </div>
          <div class="grid-toolbar">
            <span style="font-size:0.8rem; font-weight:600;">RL action A<sub>t</sub> from ${stateName(sSel)}:</span>
            <div class="dpad">
              ${ACTIONS.map(act => `<button type="button" class="btn ${aSel === act.id ? `primary` : ``}" onclick="setCmpAction(${act.id})">${act.arrow}</button>`).join(``)}
            </div>
            ${appState.cmpStochastic ? `<button type="button" class="btn green" onclick="resampleCmpOutcome()">Resample Outcome</button>` : ``}
          </div>
          <div class="grid-board-wrap">
            ${gridHtml}
            ${gridLegendHtml(appState.cmpStochastic ? [`<span class="legend-item"><i class="swatch goal"></i> 80% intended</span>`, `<span class="legend-item"><i class="swatch slip"></i> 10% lateral slip</span>`] : [`<span class="legend-item"><i class="swatch goal"></i> Next s′ (p=1)</span>`])}
          </div>
          <div class="readout-box" style="gap:0.4rem;">
            <div style="font-family:var(--font-mono); font-size:0.72rem; color:var(--on-surface-variant);">
              <strong>True dynamics for (${stateName(sSel)}, ${ACTIONS[aSel].arrow}):</strong> ${modelSummary}
            </div>
            <div class="step-compare-grid">
              <div class="step-compare-card dp-card">
                <div class="step-compare-head">
                  <span>DP · 1 Value Iteration Step</span>
                  <span>Uses p(s′,r|s,a)</span>
                </div>
                <div class="step-compare-mono">
                  Evaluates <strong>all 4 actions</strong> via known model:<br>
                  ${dpActions.map(d => `${d.act.arrow}: ${d.expectedVal.toFixed(2)}${Math.abs(d.expectedVal - dpMaxVal) < 1e-6 ? `✓` : ``}`).join(` &nbsp; `)}
                </div>
                <div class="step-compare-result">
                  V<sub>old</sub>(${stateName(sSel)}) = ${vOldS.toFixed(2)} → V<sub>new</sub> = ${dpMaxVal.toFixed(3)} (best ${dpBest.act.arrow})
                </div>
              </div>
              <div class="step-compare-card rl-card">
                <div class="step-compare-head">
                  <span>RL · 1 Q-Learning Step</span>
                  <span>No model</span>
                </div>
                <div class="step-compare-mono">
                  Observed: (${stateName(sSel)}, ${ACTIONS[aSel].arrow}) → (r=${obs.reward >= 0 ? `+` : ``}${obs.reward.toFixed(2)}, s′=${stateName(obs.next)})<br>
                  Target = ${obs.reward.toFixed(2)} + ${g.toFixed(2)}×${obsNextV.toFixed(2)} = ${rlTarget.toFixed(3)} · other 3 actions untouched
                </div>
                <div class="step-compare-result">
                  Q(${stateName(sSel)}, ${ACTIONS[aSel].arrow}): ${vOldS.toFixed(2)} → ${rlNewQ.toFixed(3)} (step α=${alpha.toFixed(2)})
                </div>
              </div>
            </div>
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

function fitSlideColumns() {
  const theory = document.getElementById(`slide-theory`);
  const panel = document.getElementById(`grid-panel`);
  if (!theory || !panel) return;

  theory.style.fontSize = ``;
  theory.style.zoom = ``;
  panel.style.zoom = ``;

  const board = panel.querySelector(`.grid-board`);
  if (board) board.style.width = ``;

  if (window.innerWidth <= 960) return;

  // 1. Auto-size left column typography to largest size that fits height cleanly (keeps 100% width!)
  const katexBlocks = theory.querySelectorAll(`.formula-katex`);
  katexBlocks.forEach((el) => { el.style.fontSize = ``; });

  if (theory.clientHeight > 0 && theory.scrollHeight > theory.clientHeight + 2) {
    const basePx = parseFloat(getComputedStyle(theory).fontSize) || 18;
    let lo = 0.66;
    let hi = 1.0;
    for (let i = 0; i < 8; i++) {
      const mid = (lo + hi) / 2;
      theory.style.fontSize = `${(basePx * mid).toFixed(2)}px`;
      if (theory.scrollHeight <= theory.clientHeight + 1) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    theory.style.fontSize = `${(basePx * lo).toFixed(2)}px`;
  }

  // Fit wide KaTeX equations cleanly inside their formula box without any scrollbars
  katexBlocks.forEach((el) => {
    const availW = el.clientWidth;
    const neededW = el.scrollWidth;
    if (availW > 0 && neededW > availW + 1) {
      const ratio = Math.max(0.65, (availW / neededW) * 0.98);
      el.style.fontSize = `${(ratio * 100).toFixed(1)}%`;
    }
  });

  // 2. Auto-size 5x5 grid board to fill exact available square space inside right panel
  const boardWrap = panel.querySelector(`.grid-board-wrap`);
  if (board && boardWrap) {
    const legend = boardWrap.querySelector(`.grid-legend`);
    const legendH = legend ? legend.offsetHeight + 10 : 0;
    const availW = boardWrap.clientWidth;
    const availH = boardWrap.clientHeight - legendH;
    if (availW > 0 && availH > 0) {
      const size = Math.floor(Math.min(availW, availH));
      board.style.width = `${Math.max(165, Math.min(540, size))}px`;
    }
  }
}

function toggleFullscreen() {
  if (!document.fullscreenElement) {
    document.documentElement.requestFullscreen?.().catch(() => {});
  } else {
    document.exitFullscreen?.().catch(() => {});
  }
}

function updateFullscreenButton() {
  const btn = document.getElementById(`btn-fullscreen`);
  if (!btn) return;
  btn.textContent = document.fullscreenElement ? `✕ Exit` : `⛶ Present`;
}

function renderCurrentSlide() {
  const slide = SLIDES[appState.slideIndex];
  if (!slide) return;

  renderLeftColumn(slide);
  renderRightColumn(slide);
  renderDotNav();

  const headerChip = document.getElementById(`section-chip`);
  if (headerChip) headerChip.textContent = slide.section;

  const navCounter = document.getElementById(`nav-counter`);
  if (navCounter) navCounter.textContent = `${slide.id} / ${SLIDES.length} · ${slide.shortTitle}`;

  const fill = document.getElementById(`progress-fill`);
  if (fill) fill.style.width = `${((slide.id) / SLIDES.length) * 100}%`;

  const prevBtn = document.getElementById(`btn-prev`);
  if (prevBtn) prevBtn.disabled = appState.slideIndex === 0;

  const nextBtn = document.getElementById(`btn-next`);
  if (nextBtn) {
    nextBtn.disabled = appState.slideIndex === SLIDES.length - 1;
    nextBtn.textContent = appState.slideIndex === SLIDES.length - 1 ? `End` : `Next →`;
  }

  requestAnimationFrame(fitSlideColumns);
}

document.addEventListener(`keydown`, function (e) {
  const tag = document.activeElement ? document.activeElement.tagName : ``;
  if (tag === `INPUT` || tag === `TEXTAREA` || tag === `SELECT`) return;
  if (e.key === `ArrowRight` || e.key === `PageDown` || e.key === ` `) {
    e.preventDefault();
    nextSlide();
  } else if (e.key === `ArrowLeft` || e.key === `PageUp`) {
    e.preventDefault();
    prevSlide();
  } else if (e.key === `Home`) {
    e.preventDefault();
    goToSlide(0);
  } else if (e.key === `End`) {
    e.preventDefault();
    goToSlide(SLIDES.length - 1);
  } else if (e.key === `f` || e.key === `F`) {
    e.preventDefault();
    toggleFullscreen();
  }
});

document.addEventListener(`fullscreenchange`, () => {
  updateFullscreenButton();
  requestAnimationFrame(fitSlideColumns);
});

window.addEventListener(`resize`, () => {
  requestAnimationFrame(fitSlideColumns);
});

if (document.fonts && document.fonts.ready) {
  document.fonts.ready.then(() => requestAnimationFrame(fitSlideColumns));
}

// Initial render
renderCurrentSlide();
