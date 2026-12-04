'''
This file will contain code for performing your comparisons. It should perform (or have a setting that lets us perform) ***ALL*** your comparisons when run. 
We recommend adding the ability to run a subset of the comparisons for testing purposes (as illustrated below). 
'''

import math
import random
import time
import csv

import problems as prb
import algorithms as alg

SAVE_CSV = True

# Shared tabular-tractable Pac-Man layouts (DEFAULT_LAYOUT in problems.py is used for large-scale tests)
SMALL_LAYOUT = [
  "#####",
  "#P .#",
  "#.#.#",
  "#. G#",
  "#####",
]

SMALL_2GHOST_LAYOUT = [
  "#######",
  "#P . .#",
  "#.#.# #",
  "#G . G#",
  "#######",
]

MEDIUM_LAYOUT = [
  "#######",
  "#P . .#",
  "#.#.# #",
  "#  . G#",
  "#######",
]


# Environment factory helpers so every comparison runs consistent configs
def make_pacman_small():
  return prb.PacMan(layout=SMALL_LAYOUT, max_idle_ticks=30, max_ticks=60)

def make_pacman_medium():
  return prb.PacMan(layout=MEDIUM_LAYOUT, max_idle_ticks=40, max_ticks=80)

def make_pacman_large():
  return prb.PacMan(max_idle_ticks=60, max_ticks=150)

def make_ballcatch_small():
  return prb.BallCatch(height=6, width=6, paddle_width=2, num_balls=1, ball_speed=1, max_misses=3, max_ticks=50)

def make_ballcatch_medium():
  return prb.BallCatch(height=6, width=5, paddle_width=2, num_balls=2, ball_speed=1, max_misses=3, max_ticks=50)

def make_ballcatch_large():
  return prb.BallCatch(height=10, width=10, paddle_width=5, num_balls=5, ball_speed=1, max_misses=5, max_ticks=80)

def make_ballcatch_xlarge():
  return prb.BallCatch(height=15, width=20, paddle_width=10, num_balls=8, ball_speed=1, max_misses=8, max_ticks=100)

class UnconstrainedBallCatch(prb.BallCatch):
  # Variant for risk/cluster hypothesis: balls spawn anywhere across width so the agent
  # may need to sacrifice an isolated ball (accepting a miss) to stay under a larger cluster
  def _spawnBall(self):
    y = 0
    top_xs = {int(ball["x"]) for ball in self.balls if int(ball["y"]) == y}
    candidates = [x for x in range(self.width) if x not in top_xs]
    if not candidates:
      candidates = list(range(self.width))
    return {"x": random.choice(candidates), "y": y, "speed": self.ball_speed}


def make_pacman_small_2ghost():
  return prb.PacMan(layout=SMALL_2GHOST_LAYOUT, max_idle_ticks=40, max_ticks=80)

def make_ballcatch_risk_cluster():
  return UnconstrainedBallCatch(height=10, width=10, paddle_width=4, num_balls=4, ball_speed=1, max_misses=10, max_ticks=80)

# 11x11 layout with 3 ghosts
LARGE_3GHOST_LAYOUT = [
  "###########",
  "#...G#....#",
  "#.##.#.##.#",
  "#....G....#",
  "#.##.#.##.#",
  "#....G....#",
  "#.##.#.##.#",
  "#....#....#",
  "#.##...##.#",
  "#....P....#",
  "###########",
]

def make_pacman_large_3ghost():
  return prb.PacMan(layout=LARGE_3GHOST_LAYOUT, max_idle_ticks=60, max_ticks=150)

def make_ballcatch_risk_hard():
  return UnconstrainedBallCatch(height=10, width=10, paddle_width=3, num_balls=5, ball_speed=1, max_misses=10, max_ticks=80)

def _mean_std(values):
  if not values:
    return 0.0, 0.0
  mean = sum(values) / float(len(values))
  var = sum((v - mean) ** 2 for v in values) / float(len(values))
  return mean, math.sqrt(var)


def evaluate_agent(agent, env_fn, episodes=100, gamma=0.95, seed=None):
  # Run greedy evaluation episodes and track win rate, score, discounted return, start-state Q, and failure metrics
  if seed is not None:
    random.seed(seed)
  if hasattr(agent, "set_eval_mode"):
    agent.set_eval_mode()

  env = env_fn()
  wins, scores, returns, disc_returns, ticks, start_qs, failures = [], [], [], [], [], [], []

  for _ in range(episodes):
    env.reset()
    s0 = alg.get_state_key(env)
    if hasattr(agent, "get_max_q_value"):
      start_qs.append(agent.get_max_q_value(env, s0, env.getLegalMoves()))

    ep_r = 0.0
    ep_dr = 0.0
    discount = 1.0
    while not env.isTerminal():
      move = agent.getMove(env)
      env.doMove(move)
      r = getattr(env, "last_reward", 0.0)
      ep_r += r
      ep_dr += discount * r
      discount *= gamma

    wins.append(1.0 if env.getWinner() == 0 else 0.0)
    scores.append(float(getattr(env, "score", 0)))
    returns.append(ep_r)
    disc_returns.append(ep_dr)
    ticks.append(float(getattr(env, "ticks", 0)))

    # Track ghost deaths for Pac-Man and average misses for BallCatch
    if isinstance(env, prb.PacMan):
      died = any(env.pacman == g["position"] for g in env.ghosts)
      failures.append(1.0 if died else 0.0)
    elif isinstance(env, prb.BallCatch):
      failures.append(float(env.misses))
    else:
      failures.append(0.0)

  avg_score, std_score = _mean_std(scores)
  avg_ret, _ = _mean_std(returns)
  avg_dr, _ = _mean_std(disc_returns)
  avg_ticks, _ = _mean_std(ticks)
  avg_fail, _ = _mean_std(failures)
  avg_sq, _ = _mean_std(start_qs)

  return {
    "win_rate": 100.0 * sum(wins) / float(episodes),
    "avg_score": avg_score,
    "std_score": std_score,
    "avg_return": avg_ret,
    "avg_disc_return": avg_dr,
    "avg_start_q": avg_sq,
    "bias": (avg_sq - avg_dr) if start_qs else 0.0,
    "avg_ticks": avg_ticks,
    "avg_failure": avg_fail,
  }


def run_experiment(label, agent_fn, env_fn, train_episodes=1000, eval_episodes=100,
                   seeds=(0, 1, 2), gamma=0.95, train=True):
  # Train and evaluate an agent across multiple seeds and aggregate summary stats + training histories
  t0 = time.time()
  seed_evals = []
  histories = []
  states_counts = []
  last_agent = None

  for s in seeds:
    random.seed(s)
    agent = agent_fn()
    if train and hasattr(agent, "train"):
      hist = agent.train(env_fn(), episodes=train_episodes)
      histories.append(hist)
    ev = evaluate_agent(agent, env_fn, episodes=eval_episodes, gamma=gamma, seed=10000 + s)
    seed_evals.append(ev)
    states_counts.append(len(agent.visited_states) if hasattr(agent, "visited_states") else 0)
    last_agent = agent

  elapsed = time.time() - t0
  win_mean, win_std = _mean_std([e["win_rate"] for e in seed_evals])
  score_mean, score_std = _mean_std([e["avg_score"] for e in seed_evals])
  dr_mean, _ = _mean_std([e["avg_disc_return"] for e in seed_evals])
  sq_mean, _ = _mean_std([e["avg_start_q"] for e in seed_evals])
  bias_mean, _ = _mean_std([e["bias"] for e in seed_evals])
  ticks_mean, _ = _mean_std([e["avg_ticks"] for e in seed_evals])
  fail_mean, _ = _mean_std([e["avg_failure"] for e in seed_evals])
  states_mean, _ = _mean_std(states_counts)

  return {
    "label": label,
    "win_rate": win_mean,
    "win_std": win_std,
    "avg_score": score_mean,
    "score_std": score_std,
    "avg_disc_return": dr_mean,
    "avg_start_q": sq_mean,
    "bias": bias_mean,
    "avg_ticks": ticks_mean,
    "avg_failure": fail_mean,
    "states": int(round(states_mean)),
    "elapsed": elapsed,
    "histories": histories,
    "agent": last_agent,
  }


def print_summary_table(title, rows, fail_label="Fail"):
  # Print a formatted comparison summary table to the terminal
  print(f"\n=== {title} ===")
  header = (
    f"{'Agent':<26} | {'Win %':>7} | {'Score (±Std)':>15} | {'DiscRet':>8} | "
    f"{'StartQ':>8} | {'Bias':>7} | {fail_label:>7} | {'States':>7} | {'Time(s)':>7}"
  )
  print(header)
  print("-" * len(header))
  for r in rows:
    score_str = f"{r['avg_score']:6.2f} ±{r['score_std']:5.2f}"
    print(
      f"{r['label']:<26} | {r['win_rate']:6.1f}% | {score_str:>15} | "
      f"{r['avg_disc_return']:8.2f} | {r['avg_start_q']:8.2f} | {r['bias']:+7.2f} | "
      f"{r['avg_failure']:7.2f} | {r['states']:7d} | {r['elapsed']:7.2f}"
    )


def save_summary_csv(filename, scenario_name, rows, append=False):
  # Save summary metrics to CSV so every number in the final report is reproducible from comparisons.py
  if not SAVE_CSV:
    return
  fieldnames = [
    "scenario", "agent", "win_rate", "win_std", "avg_score", "score_std",
    "avg_disc_return", "avg_start_q", "bias", "avg_ticks", "avg_failure", "states", "elapsed_s"
  ]
  mode = "a" if append else "w"
  with open(filename, mode, newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    if not append:
      writer.writeheader()
    for r in rows:
      writer.writerow({
        "scenario": scenario_name,
        "agent": r["label"],
        "win_rate": round(r["win_rate"], 3),
        "win_std": round(r["win_std"], 3),
        "avg_score": round(r["avg_score"], 3),
        "score_std": round(r["score_std"], 3),
        "avg_disc_return": round(r["avg_disc_return"], 3),
        "avg_start_q": round(r["avg_start_q"], 3),
        "bias": round(r["bias"], 3),
        "avg_ticks": round(r["avg_ticks"], 3),
        "avg_failure": round(r["avg_failure"], 3),
        "states": r["states"],
        "elapsed_s": round(r["elapsed"], 3),
      })


def save_histories_csv(filename, scenario_name, rows, append=False):
  # Save episode-by-episode mean learning curves (averaged across seeds) for plotting
  if not SAVE_CSV:
    return
  fieldnames = [
    "scenario", "agent", "episode", "avg_reward", "avg_discounted_return",
    "avg_start_q", "est_bias", "win_rate", "avg_states_visited"
  ]
  mode = "a" if append else "w"
  with open(filename, mode, newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    if not append:
      writer.writeheader()
    for r in rows:
      hists = r.get("histories", [])
      if not hists:
        continue
      n_eps = min(len(h["rewards"]) for h in hists)
      n_seeds = float(len(hists))
      for ep in range(n_eps):
        avg_r = sum(h["rewards"][ep] for h in hists) / n_seeds
        avg_dr = sum(h["discounted_returns"][ep] for h in hists) / n_seeds
        avg_sq = sum(h["start_q_values"][ep] for h in hists) / n_seeds
        win_r = 100.0 * sum(h["wins"][ep] for h in hists) / n_seeds
        avg_st = sum(h["states_visited"][ep] for h in hists) / n_seeds
        writer.writerow({
          "scenario": scenario_name,
          "agent": r["label"],
          "episode": ep + 1,
          "avg_reward": round(avg_r, 3),
          "avg_discounted_return": round(avg_dr, 3),
          "avg_start_q": round(avg_sq, 3),
          "est_bias": round(avg_sq - avg_dr, 3),
          "win_rate": round(win_r, 3),
          "avg_states_visited": round(avg_st, 1),
        })


def save_weights_csv(filename, scenario_name, rows, append=False):
  # Save learned linear feature weights for Approximate Q agents
  if not SAVE_CSV:
    return
  fieldnames = ["scenario", "agent", "feature", "weight"]
  mode = "a" if append else "w"
  with open(filename, mode, newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    if not append:
      writer.writeheader()
    for r in rows:
      agent = r.get("agent")
      if agent is not None and hasattr(agent, "get_weights"):
        for feat, val in sorted(agent.get_weights().items()):
          writer.writerow({
            "scenario": scenario_name,
            "agent": r["label"],
            "feature": feat,
            "weight": round(val, 4),
          })

# Comparison 1: Estimation Bias
def run_comp1_estimation_bias(seeds=(0, 1, 2, 3, 4)):
  # Comparison 1: Tabular Q-Learning vs. Double Q-Learning (Estimation Bias & Failure Rates)
  print("\n" + "=" * 80)
  print("COMPARISON 1: Tabular Q-Learning vs. Double Q-Learning (Estimation Bias)")
  print("=" * 80)

  scenarios = [
    ("PacMan SMALL (1 ghost)", make_pacman_small, 2500, 0.997, "Death"),
    ("PacMan MEDIUM (1 ghost)", make_pacman_medium, 4000, 0.9985, "Death"),
    ("PacMan SMALL_2GHOST (2 ghosts)", make_pacman_small_2ghost, 5000, 0.999, "Death"),
    ("BallCatch 6x6 (1 ball)", make_ballcatch_small, 2000, 0.997, "Misses"),
    ("BallCatch 6x5 (2 balls)", make_ballcatch_medium, 3500, 0.9985, "Misses"),
  ]

  summary_csv = "comp1_bias_summary.csv"
  history_csv = "comp1_bias_histories.csv"

  for idx, (title, env_fn, train_eps, eps_decay, fail_label) in enumerate(scenarios):
    rows = [
      run_experiment(
        "Random", lambda: alg.RandomAgent(), env_fn,
        train_episodes=0, eval_episodes=100, seeds=seeds, train=False
      ),
      run_experiment(
        "Tabular Q (alpha=0.2)",
        lambda d=eps_decay: alg.TabularQLearningAgent(alpha=0.2, gamma=0.95, epsilon_decay=d),
        env_fn, train_episodes=train_eps, eval_episodes=100, seeds=seeds
      ),
      run_experiment(
        "Double Q (alpha=0.2)",
        lambda d=eps_decay: alg.DoubleQLearningAgent(alpha=0.2, gamma=0.95, epsilon_decay=d),
        env_fn, train_episodes=train_eps, eval_episodes=100, seeds=seeds
      ),
      run_experiment(
        "Tabular Q (alpha=0.5)",
        lambda d=eps_decay: alg.TabularQLearningAgent(alpha=0.5, gamma=0.95, epsilon_decay=d),
        env_fn, train_episodes=train_eps, eval_episodes=100, seeds=seeds
      ),
      run_experiment(
        "Double Q (alpha=0.5)",
        lambda d=eps_decay: alg.DoubleQLearningAgent(alpha=0.5, gamma=0.95, epsilon_decay=d),
        env_fn, train_episodes=train_eps, eval_episodes=100, seeds=seeds
      ),
    ]
    print_summary_table(f"Comp 1 - {title}", rows, fail_label=fail_label)
    save_summary_csv(summary_csv, title, rows, append=(idx > 0))
    save_histories_csv(history_csv, title, rows, append=(idx > 0))

  if SAVE_CSV:
    print(f"\nSaved Comparison 1 results to {summary_csv} and {history_csv}")


# Comparison 2: Generalization & Scalability
def run_transfer_experiment(label, agent_fn, train_env_fn, test_env_fn, train_episodes=1000,
                            eval_episodes=100, seeds=(0, 1, 2), gamma=0.95):
  # Train on a smaller environment, freeze learning, and evaluate zero-shot on a larger unseen environment
  t0 = time.time()
  seed_evals = []
  states_counts = []
  last_agent = None

  for s in seeds:
    random.seed(s)
    agent = agent_fn()
    if train_episodes > 0 and hasattr(agent, "train"):
      agent.train(train_env_fn(), episodes=train_episodes)
    ev = evaluate_agent(agent, test_env_fn, episodes=eval_episodes, gamma=gamma, seed=20000 + s)
    seed_evals.append(ev)
    states_counts.append(len(agent.visited_states) if hasattr(agent, "visited_states") else 0)
    last_agent = agent

  elapsed = time.time() - t0
  win_mean, win_std = _mean_std([e["win_rate"] for e in seed_evals])
  score_mean, score_std = _mean_std([e["avg_score"] for e in seed_evals])
  dr_mean, _ = _mean_std([e["avg_disc_return"] for e in seed_evals])
  sq_mean, _ = _mean_std([e["avg_start_q"] for e in seed_evals])
  bias_mean, _ = _mean_std([e["bias"] for e in seed_evals])
  ticks_mean, _ = _mean_std([e["avg_ticks"] for e in seed_evals])
  fail_mean, _ = _mean_std([e["avg_failure"] for e in seed_evals])
  states_mean, _ = _mean_std(states_counts)

  return {
    "label": label,
    "win_rate": win_mean,
    "win_std": win_std,
    "avg_score": score_mean,
    "score_std": score_std,
    "avg_disc_return": dr_mean,
    "avg_start_q": sq_mean,
    "bias": bias_mean,
    "avg_ticks": ticks_mean,
    "avg_failure": fail_mean,
    "states": int(round(states_mean)),
    "elapsed": elapsed,
    "histories": [],
    "agent": last_agent,
  }


def run_comp2_generalization_scalability(seeds=(0, 1, 2)):
  # Comparison 2: Tabular Q-Learning vs. Approximate Q-Learning (Scaling + Zero-Shot Transfer)
  print("\n" + "=" * 80)
  print("COMPARISON 2: Tabular Q vs. Approximate Q (Generalization & Scalability)")
  print("=" * 80)

  scaling_scenarios = [
    ("PacMan SMALL (5x5, 1G)", make_pacman_small, 1200, 0.996, 0.995, "Death"),
    ("PacMan MEDIUM (5x7, 1G)", make_pacman_medium, 2000, 0.998, 0.997, "Death"),
    ("PacMan LARGE (11x11, 2G)", make_pacman_large, 250, 0.99, 0.99, "Death"),
    ("BallCatch SMALL (6x6, 1B)", make_ballcatch_small, 1000, 0.996, 0.995, "Misses"),
    ("BallCatch MEDIUM (6x5, 2B)", make_ballcatch_medium, 1800, 0.997, 0.996, "Misses"),
    ("BallCatch LARGE (10x10, 5B)", make_ballcatch_large, 350, 0.992, 0.992, "Misses"),
    ("BallCatch XLARGE (15x20, 8B)", make_ballcatch_xlarge, 250, 0.99, 0.99, "Misses"),
  ]

  summary_csv = "comp2_scalability_summary.csv"
  history_csv = "comp2_scalability_histories.csv"
  weights_csv = "comp2_scalability_weights.csv"

  # Part A: In-environment scaling ladder
  for idx, (title, env_fn, train_eps, tab_decay, aql_decay, fail_label) in enumerate(scaling_scenarios):
    rows = [
      run_experiment(
        "Random", lambda: alg.RandomAgent(), env_fn,
        train_episodes=0, eval_episodes=100, seeds=seeds, train=False
      ),
      run_experiment(
        "Tabular Q-Learning",
        lambda d=tab_decay: alg.TabularQLearningAgent(alpha=0.2, gamma=0.95, epsilon_decay=d),
        env_fn, train_episodes=train_eps, eval_episodes=100, seeds=seeds
      ),
      run_experiment(
        "Approximate Q-Learning",
        lambda d=aql_decay: alg.ApproximateQLearningAgent(alpha=0.01, gamma=0.95, epsilon_decay=d),
        env_fn, train_episodes=train_eps, eval_episodes=100, seeds=seeds
      ),
    ]
    print_summary_table(f"Comp 2 Scaling - {title}", rows, fail_label=fail_label)
    save_summary_csv(summary_csv, f"Scaling: {title}", rows, append=(idx > 0))
    save_histories_csv(history_csv, f"Scaling: {title}", rows, append=(idx > 0))
    save_weights_csv(weights_csv, f"Scaling: {title}", rows, append=(idx > 0))

  # Part B: Zero-shot transfer from smaller training environment to larger unseen environment
  transfer_pm = [
    run_transfer_experiment("Random (on 11x11)", lambda: alg.RandomAgent(), make_pacman_medium, make_pacman_large, 0, eval_episodes=100, seeds=seeds),
    run_transfer_experiment("Tabular Q (MEDIUM -> 11x11)", lambda: alg.TabularQLearningAgent(alpha=0.2, gamma=0.95, epsilon_decay=0.997), make_pacman_medium, make_pacman_large, 1500, eval_episodes=100, seeds=seeds),
    run_transfer_experiment("Approx Q (MEDIUM -> 11x11)", lambda: alg.ApproximateQLearningAgent(alpha=0.01, gamma=0.95, epsilon_decay=0.996), make_pacman_medium, make_pacman_large, 600, eval_episodes=100, seeds=seeds),
  ]
  print_summary_table("Comp 2 Transfer - PacMan MEDIUM -> LARGE 11x11", transfer_pm, fail_label="Death")
  save_summary_csv(summary_csv, "Transfer: PacMan MEDIUM -> LARGE 11x11", transfer_pm, append=True)

  transfer_bc = [
    run_transfer_experiment("Random (on 15x20 8B)", lambda: alg.RandomAgent(), make_ballcatch_medium, make_ballcatch_xlarge, 0, eval_episodes=100, seeds=seeds),
    run_transfer_experiment("Tabular Q (6x5 2B -> 15x20 8B)", lambda: alg.TabularQLearningAgent(alpha=0.2, gamma=0.95, epsilon_decay=0.997), make_ballcatch_medium, make_ballcatch_xlarge, 1500, eval_episodes=100, seeds=seeds),
    run_transfer_experiment("Approx Q (6x5 2B -> 15x20 8B)", lambda: alg.ApproximateQLearningAgent(alpha=0.01, gamma=0.95, epsilon_decay=0.996), make_ballcatch_medium, make_ballcatch_xlarge, 800, eval_episodes=100, seeds=seeds),
  ]
  print_summary_table("Comp 2 Transfer - BallCatch 6x5 2B -> 15x20 8B", transfer_bc, fail_label="Misses")
  save_summary_csv(summary_csv, "Transfer: BallCatch 6x5 2B -> 15x20 8B", transfer_bc, append=True)

  if SAVE_CSV:
    print(f"\nSaved Comparison 2 results to {summary_csv}, {history_csv}, and {weights_csv}")

# Comparison 3: Feature Weight Importance & Exploration / Risk Analysis
# Establish a table of learned Approximate Q feature weights across scenarios to analyze which features are most important for survival vs. scoring, and how risk trade-offs affect exploration and learning.
def print_weight_comparison_table(title, named_rows):
  # Print a side-by-side table of learned Approximate Q feature weights across scenarios
  print(f"\n=== {title} ===")
  all_feats = sorted({k for _, r in named_rows for k in r["agent"].get_weights().keys()})
  col_w = 15
  header = f"{'Feature':<28} | " + " | ".join(f"{name:>{col_w}}" for name, _ in named_rows)
  print(header)
  print("-" * len(header))
  for feat in all_feats:
    vals = [r["agent"].get_weights().get(feat, 0.0) for _, r in named_rows]
    print(f"{feat:<28} | " + " | ".join(f"{v:+{col_w}.2f}" for v in vals))


def run_comp3_feature_weights_and_risk(seeds=(0, 1, 2)):
  print("\n" + "=" * 80)
  print("COMPARISON 3: Feature Weight Importance, Risk Trade-Offs & Exploration")
  print("=" * 80)

  summary_csv = "comp3_risk_summary.csv"
  history_csv = "comp3_risk_histories.csv"
  weights_csv = "comp3_risk_weights.csv"
  wrote_any = False

  # Part 3A: Pac-Man survival vs. scoring feature weights as ghost count rises (1G -> 2G -> 3G)
  pm_weight_cols = []
  pm_scenarios = [
    ("Medium (1G)", "PacMan MEDIUM (1 ghost)", make_pacman_medium, 600),
    ("Small (2G)",  "PacMan SMALL_2GHOST (2 ghosts)", make_pacman_small_2ghost, 800),
    ("Large (2G)",  "PacMan LARGE (11x11, 2 ghosts)", make_pacman_large, 250),
    ("Large (3G)",  "PacMan LARGE_3GHOST (11x11, 3 ghosts)", make_pacman_large_3ghost, 250),
  ]
  for short_name, title, env_fn, train_eps in pm_scenarios:
    rows = [
      run_experiment("Random", lambda: alg.RandomAgent(), env_fn, train_episodes=0, eval_episodes=100, seeds=seeds, train=False),
      run_experiment(
        "Approximate Q-Learning",
        lambda: alg.ApproximateQLearningAgent(alpha=0.01, gamma=0.95, epsilon_decay=0.992),
        env_fn, train_episodes=train_eps, eval_episodes=100, seeds=seeds
      ),
    ]
    print_summary_table(f"Comp 3A - {title}", rows, fail_label="Death")
    save_summary_csv(summary_csv, f"3A: {title}", rows, append=wrote_any)
    save_histories_csv(history_csv, f"3A: {title}", rows, append=wrote_any)
    save_weights_csv(weights_csv, f"3A: {title}", rows, append=wrote_any)
    wrote_any = True
    pm_weight_cols.append((short_name, rows[1]))

  print_weight_comparison_table("Comp 3A - Learned Pac-Man Weights Across Ghost Risk", pm_weight_cols)

  # Part 3B: BallCatch constrained vs. unconstrained risk/cluster trade-off
  bc_weight_cols = []
  bc_scenarios = [
    ("Constrained 5B",  "BallCatch Constrained (10x10, pw=5, 5B)", make_ballcatch_large, 400),
    ("Risk Cluster 4B", "BallCatch Unconstrained (10x10, pw=4, 4B)", make_ballcatch_risk_cluster, 500),
    ("Risk Hard 5B",    "BallCatch Unconstrained Hard (10x10, pw=3, 5B)", make_ballcatch_risk_hard, 500),
  ]
  for short_name, title, env_fn, train_eps in bc_scenarios:
    rows = [
      run_experiment("Random", lambda: alg.RandomAgent(), env_fn, train_episodes=0, eval_episodes=100, seeds=seeds, train=False),
      run_experiment(
        "Tabular Q-Learning",
        lambda: alg.TabularQLearningAgent(alpha=0.2, gamma=0.95, epsilon_decay=0.994),
        env_fn, train_episodes=train_eps, eval_episodes=100, seeds=seeds
      ),
      run_experiment(
        "Approximate Q-Learning",
        lambda: alg.ApproximateQLearningAgent(alpha=0.01, gamma=0.95, epsilon_decay=0.994),
        env_fn, train_episodes=train_eps, eval_episodes=100, seeds=seeds
      ),
    ]
    print_summary_table(f"Comp 3B - {title}", rows, fail_label="Misses")
    save_summary_csv(summary_csv, f"3B: {title}", rows, append=True)
    save_histories_csv(history_csv, f"3B: {title}", rows, append=True)
    save_weights_csv(weights_csv, f"3B: {title}", rows, append=True)
    bc_weight_cols.append((short_name, rows[2]))

  print_weight_comparison_table("Comp 3B - Learned BallCatch Weights (Constrained vs. Risk/Cluster)", bc_weight_cols)

  # Part 3C: Exploration rate (epsilon decay) sweep on high-risk 2-ghost Pac-Man
  exp_rows = []
  for label, decay in [("Fast (0.985)", 0.985), ("Balanced (0.995)", 0.995), ("Slow (0.999)", 0.999)]:
    exp_rows.append(run_experiment(
      f"Tabular Q - {label}",
      lambda d=decay: alg.TabularQLearningAgent(alpha=0.2, gamma=0.95, epsilon_decay=d),
      make_pacman_small_2ghost, train_episodes=1500, eval_episodes=100, seeds=seeds
    ))
    exp_rows.append(run_experiment(
      f"Double Q  - {label}",
      lambda d=decay: alg.DoubleQLearningAgent(alpha=0.2, gamma=0.95, epsilon_decay=d),
      make_pacman_small_2ghost, train_episodes=1500, eval_episodes=100, seeds=seeds
    ))
    exp_rows.append(run_experiment(
      f"Approx Q  - {label}",
      lambda d=decay: alg.ApproximateQLearningAgent(alpha=0.01, gamma=0.95, epsilon_decay=d),
      make_pacman_small_2ghost, train_episodes=600, eval_episodes=100, seeds=seeds
    ))
  print_summary_table("Comp 3C - Exploration Decay Sweep (PacMan SMALL_2GHOST)", exp_rows, fail_label="Death")
  save_summary_csv(summary_csv, "3C: Exploration Sweep (PacMan SMALL_2GHOST)", exp_rows, append=True)

  if SAVE_CSV:
    print(f"\nSaved Comparison 3 results to {summary_csv}, {history_csv}, and {weights_csv}")

# Select which comparisons to run:
#   0: Quick sanity check of all 4 agents on small PacMan & BallCatch
#   1: Tabular Q vs. Double Q — Estimation Bias
#   2: Tabular Q vs. Approximate Q — Generalization & Scalability
#   3: Feature Weight Importance & Exploration / Risk Analysis
compsToRun = [1, 2, 3]

# Fixed to run with main 
if __name__ == "__main__":
  if 0 in compsToRun:
    for title, env_fn, eps in [
      ("Sanity Check: PacMan SMALL_LAYOUT", make_pacman_small, 1000),
      ("Sanity Check: BallCatch 6x6 1-Ball", make_ballcatch_small, 1000),
    ]:
      rows = [
        run_experiment("Random", lambda: alg.RandomAgent(), env_fn, train_episodes=0, eval_episodes=100, seeds=(0,), train=False),
        run_experiment("Tabular Q-Learning", lambda: alg.TabularQLearningAgent(alpha=0.2, gamma=0.95, epsilon_decay=0.996), env_fn, train_episodes=eps, eval_episodes=100, seeds=(0,)),
        run_experiment("Double Q-Learning", lambda: alg.DoubleQLearningAgent(alpha=0.2, gamma=0.95, epsilon_decay=0.996), env_fn, train_episodes=eps, eval_episodes=100, seeds=(0,)),
        run_experiment("Approximate Q-Learning", lambda: alg.ApproximateQLearningAgent(alpha=0.01, gamma=0.95, epsilon_decay=0.995), env_fn, train_episodes=eps, eval_episodes=100, seeds=(0,)),
      ]
      print_summary_table(title, rows)

  if 1 in compsToRun:
    run_comp1_estimation_bias()

  if 2 in compsToRun:
    run_comp2_generalization_scalability()

  if 3 in compsToRun:
    run_comp3_feature_weights_and_risk()




# compsToRun = [0]

# if 0 in compsToRun: 
#   winsZero=0
#   winsOne=0
#   draws=0
   
#   for i in range(100):
#     compGame = prb.Game(prb.TicTacToe(),alg.RandomAgent(),alg.RandomAgent(),False)
#     outcome  = compGame.playGame()
#     if outcome == 0:
#       winsZero+=1
#     if outcome == 1:
#       winsOne+=1
#     if outcome == -1:
#       draws+=1  
      
#   print(f"P0 Wins: {winsZero}\nP1 Wins: {winsOne}\nDraws: {draws}")  
  
