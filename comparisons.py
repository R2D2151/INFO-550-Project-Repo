'''
This file will contain code for performing your comparisons. It should perform (or have a setting that lets us perform) ***ALL*** your comparisons when run. 
We recommend adding the ability to run a subset of the comparisons for testing purposes (as illustrated below). 
'''

import math
import random
import time

import problems as prb
import algorithms as alg


# Shared tabular-tractable Pac-Man layouts (DEFAULT_LAYOUT in problems.py is used for large-scale tests)
SMALL_LAYOUT = [
  "#####",
  "#P .#",
  "#.#.#",
  "#. G#",
  "#####",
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


def print_summary_table(title, rows):
  # Print a formatted comparison summary table to the terminal
  print(f"\n=== {title} ===")
  header = f"{'Agent':<26} | {'Win %':>7} | {'Score':>8} | {'DiscRet':>8} | {'StartQ':>8} | {'Bias':>7} | {'States':>7} | {'Time(s)':>7}"
  print(header)
  print("-" * len(header))
  for r in rows:
    print(
      f"{r['label']:<26} | {r['win_rate']:6.1f}% | {r['avg_score']:8.2f} | "
      f"{r['avg_disc_return']:8.2f} | {r['avg_start_q']:8.2f} | {r['bias']:+7.2f} | "
      f"{r['states']:7d} | {r['elapsed']:7.2f}"
    )


# Select which comparisons to run:
#   0: Quick sanity check of all 4 agents on small PacMan & BallCatch
#   1: (Commit 7) Tabular Q vs. Double Q — Estimation Bias
#   2: (Commit 8) Tabular Q vs. Approximate Q — Generalization & Scalability
#   3: (Commit 9) Feature Weight Importance & Exploration / Risk Analysis
compsToRun = [0]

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
  
