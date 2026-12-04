import problems as prb
import algorithms as alg

import random
import cv2
'''
This file will contain the code needed to run a demonstration of your project. 

For the progress report, it should contain code that shows a brief demonstration of random agents attempting to solve each problem. 

For the final report, it should contain code that shows a brief demonstration of each algorithm attempting to solve each problem. 

In both cases, to make sure we can grade these all in time, please ensure that each demonstration is just long enough to show some
meaningful behavior. If your problem is chess playing, for example, you might show 5 moves from each player, where one player uses one 
algorithm and one player uses another. If your problem is snake, you might show game long enough for the player to eat two apples or die
(whichever comes first).
'''

#demoGame = prb.Game(prb.TicTacToe(),alg.RandomAgent(),alg.RandomAgent())
#demoGame.playGame()

# Smaller than default and trying to force collision
DEBUG_LAYOUT = [
        "#####",
        "#...#",
        "#.#.#",
        "#.G.#",
        "#.#.#",
        "#.G.#",
        "#.#.#",
        "#.P.#",
        "#####"
    ]
   # Small 5x5 layout (8 walkable cells, 1 ghost, 4 pellets => <= 1,024 states) tractable for Tabular Q-Learning
SMALL_LAYOUT = [
      "#####",
      "#P .#",
      "#.#.#",
      "#. G#",
      "#####",
   ]
   # Medium 5x7 figure-8 layout (13 walkable cells, 1 ghost, 4 pellets => <= 2,704 states) for tabular scaling tests
MEDIUM_LAYOUT = [
      "#######",
      "#P . .#",
      "#.#.# #",
      "#  . G#",
      "#######",
   ]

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

# Redefine a UnconstrainedBallCatch that allows balls to spawn anywhere across the width for comparison 3 demo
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
  
# pacman_env = prb.PacMan(layout=MEDIUM_LAYOUT, max_idle_ticks=30, max_ticks=50)  # Small layout for algorithms
# game = prb.Game(pacman_env, pZero=alg.RandomAgent(), verbose=True)
# game.playGame()

# # pacman_env = prb.PacMan(layout = DEBUG_LAYOUT, max_idle_ticks=30, max_ticks=50)
# # game = prb.Game(pacman_env, pZero=alg.RandomAgent(), verbose=True)
# # game.playGame()

# # catch_env = prb.BallCatch(height=10, width=10, paddle_width=5, num_balls=5,ball_speed=1, max_misses=5, max_ticks=100)
# # game = prb.Game(catch_env, pZero=alg.RandomAgent(), verbose=True)
# # game.playGame()

# # catch_env = prb.BallCatch(height=20, width=20, paddle_width=10, num_balls=8,ball_speed=1, max_misses=8, max_ticks=100)
# # game = prb.Game(catch_env, pZero=alg.RandomAgent(), verbose=True)
# # game.playGame()

# # catch_env = prb.BallCatch(height=15, width=20, paddle_width=10, num_balls=8,ball_speed=1, max_misses=8, max_ticks=100)
# # game = prb.Game(catch_env, pZero=alg.RandomAgent(), verbose=True)
# # game.playGame()

# catch_env = prb.BallCatch(height=6, width=6, paddle_width=2, num_balls=1, ball_speed=1, max_misses=3, max_ticks=50) #Small table environment
# game = prb.Game(catch_env, pZero=alg.RandomAgent(), verbose=True)
# game.playGame()

def run_visual_demo(title, agent, env, seed=0):
  # Reset environment, print agent summary (start-state Q or learned weights), and play 1 visual game
  random.seed(seed)
  env.reset()
  if hasattr(agent, "set_eval_mode"):
    agent.set_eval_mode()

  print("\n" + "=" * 65)
  print(f"DEMO: {title}")
  if hasattr(agent, "get_max_q_value"):
    s0 = alg.get_state_key(env)
    start_q = agent.get_max_q_value(env, s0, env.getLegalMoves())
    print(f"Estimated Start-State Max Q(s0): {start_q:.2f}")
  if hasattr(agent, "get_weights"):
    top_w = sorted(agent.get_weights().items(), key=lambda kv: -abs(kv[1]))[:4]
    print("Top Learned Weights:", ", ".join(f"{k}={v:+.2f}" for k, v in top_w))
  print("(Press 'q' or 'Esc' in the game window to skip to the next demo)")
  print("=" * 65)

  game = prb.Game(env, pZero=agent, verbose=True)
  game.playGame()
  try:
    cv2.destroyAllWindows()
  except Exception:
    pass

# Demo 1 (Comparison 1)
def demo_comp1_estimation_bias():
  # Demo 1 (Comparison 1): Random vs. Tabular Q vs. Double Q on small Pac-Man and BallCatch
  print("\n[Demo 1] Training Tabular Q and Double Q on Pac-Man DEFAULT...")
  random.seed(0)
  pm_tq = alg.TabularQLearningAgent(alpha=0.5, gamma=0.95, epsilon_decay=0.998)
  pm_tq.train(prb.PacMan(layout=DEBUG_LAYOUT, max_idle_ticks=40, max_ticks=60), episodes=3000)

  random.seed(0)
  pm_dq = alg.DoubleQLearningAgent(alpha=0.5, gamma=0.95, epsilon_decay=0.998)
  pm_dq.train(prb.PacMan(layout=DEBUG_LAYOUT, max_idle_ticks=40, max_ticks=60), episodes=3000)

  run_visual_demo(
    "Comp 1 - Random Agent (Pac-Man MEDIUM)",
    alg.RandomAgent(),
    prb.PacMan(layout=DEBUG_LAYOUT, max_idle_ticks=30, max_ticks=40),
    seed=1,
  )
  run_visual_demo(
    "Comp 1 - Tabular Q-Learning alpha=0.5 (Pac-Man MEDIUM)",
    pm_tq,
    prb.PacMan(layout=DEBUG_LAYOUT, max_idle_ticks=30, max_ticks=40),
    seed=1,
  )
  run_visual_demo(
    "Comp 1 - Double Q-Learning alpha=0.5 (Pac-Man MEDIUM)",
    pm_dq,
    prb.PacMan(layout=DEBUG_LAYOUT, max_idle_ticks=30, max_ticks=40),
    seed=1,
  )

  print("\n[Demo 1] Training Tabular Q and Double Q on BallCatch 6x5 (2 balls)...")
  random.seed(0)
  bc_tq = alg.TabularQLearningAgent(alpha=0.5, gamma=0.95, epsilon_decay=0.998)
  bc_tq.train(prb.BallCatch(height=6, width=5, paddle_width=2, num_balls=2, ball_speed=1, max_misses=3, max_ticks=50), episodes=3000)

  random.seed(0)
  bc_dq = alg.DoubleQLearningAgent(alpha=0.5, gamma=0.95, epsilon_decay=0.998)
  bc_dq.train(prb.BallCatch(height=6, width=5, paddle_width=2, num_balls=2, ball_speed=1, max_misses=3, max_ticks=50), episodes=3000)

  run_visual_demo(
    "Comp 1 - Tabular Q-Learning alpha=0.5 (BallCatch 6x5, 2 balls)",
    bc_tq,
    prb.BallCatch(height=6, width=5, paddle_width=2, num_balls=2, ball_speed=1, max_misses=3, max_ticks=30),
    seed=2,
  )
  run_visual_demo(
    "Comp 1 - Double Q-Learning alpha=0.5 (BallCatch 6x5, 2 balls)",
    bc_dq,
    prb.BallCatch(height=6, width=5, paddle_width=2, num_balls=2, ball_speed=1, max_misses=3, max_ticks=30),
    seed=2,
  )
# Demo 2 (Comparison 2)
def demo_comp2_scalability():
  # Demo 2 (Comparison 2): Tabular Q struggles while Approximate Q generalizes on large maps
  print("\n[Demo 2] Training Tabular Q and Approximate Q on Pac-Man 11x11 (2 ghosts)...")
  random.seed(0)
  pm_tq = alg.TabularQLearningAgent(alpha=0.2, gamma=0.95, epsilon_decay=0.99)
  pm_tq.train(prb.PacMan(max_idle_ticks=60, max_ticks=150), episodes=200)

  random.seed(0)
  pm_aql = alg.ApproximateQLearningAgent(alpha=0.01, gamma=0.95, epsilon_decay=0.985)
  pm_aql.train(prb.PacMan(max_idle_ticks=60, max_ticks=150), episodes=200)

  run_visual_demo(
    "Comp 2 - Tabular Q-Learning (Pac-Man 11x11, 2 ghosts)",
    pm_tq,
    prb.PacMan(max_idle_ticks=60, max_ticks=120),
    seed=1,
  )
  run_visual_demo(
    "Comp 2 - Approximate Q-Learning (Pac-Man 11x11, 2 ghosts)",
    pm_aql,
    prb.PacMan(max_idle_ticks=60, max_ticks=140),
    seed=1,
  )

  print("\n[Demo 2] Training Tabular Q and Approximate Q on BallCatch 10x10 (5 balls)...")
  random.seed(0)
  bc_tq = alg.TabularQLearningAgent(alpha=0.2, gamma=0.95, epsilon_decay=0.99)
  bc_tq.train(prb.BallCatch(height=10, width=10, paddle_width=5, num_balls=5, ball_speed=1, max_misses=5, max_ticks=80), episodes=250)

  random.seed(0)
  bc_aql = alg.ApproximateQLearningAgent(alpha=0.01, gamma=0.95, epsilon_decay=0.99)
  bc_aql.train(prb.BallCatch(height=10, width=10, paddle_width=5, num_balls=5, ball_speed=1, max_misses=5, max_ticks=80), episodes=250)

  run_visual_demo(
    "Comp 2 - Tabular Q-Learning (BallCatch 10x10, 5 balls)",
    bc_tq,
    prb.BallCatch(height=10, width=10, paddle_width=5, num_balls=5, ball_speed=1, max_misses=5, max_ticks=40),
    seed=2,
  )
  run_visual_demo(
    "Comp 2 - Approximate Q-Learning (BallCatch 10x10, 5 balls)",
    bc_aql,
    prb.BallCatch(height=10, width=10, paddle_width=5, num_balls=5, ball_speed=1, max_misses=5, max_ticks=40),
    seed=2,
  )

   # Demo 3 (Comparison 3)
def demo_comp3_risk_and_weights():
   # Demo 3 (Comparison 3): Approximate Q on high-risk 3-ghost Pac-Man & unconstrained cluster BallCatch
   print("\n[Demo 3] Training Approximate Q on high-risk 3-ghost Pac-Man (11x11)...")
   random.seed(0)
   pm3_aql = alg.ApproximateQLearningAgent(alpha=0.01, gamma=0.95, epsilon_decay=0.985)
   pm3_aql.train(prb.PacMan(layout=LARGE_3GHOST_LAYOUT, max_idle_ticks=60, max_ticks=150), episodes=200)

   run_visual_demo(
      "Comp 3 - Approximate Q-Learning (Pac-Man 11x11, 3 ghosts)",
      pm3_aql,
      prb.PacMan(layout=LARGE_3GHOST_LAYOUT, max_idle_ticks=60, max_ticks=120),
      seed=1,
   )

   print("\n[Demo 3] Training Approximate Q on unconstrained risk/cluster BallCatch (10x10, pw=4, 4 balls)...")
   random.seed(0)
   bc_risk_aql = alg.ApproximateQLearningAgent(alpha=0.01, gamma=0.95, epsilon_decay=0.992)
   bc_risk_aql.train(
      UnconstrainedBallCatch(height=10, width=10, paddle_width=4, num_balls=4, ball_speed=1, max_misses=10, max_ticks=80),
      episodes=400,
   )

   run_visual_demo(
      "Comp 3 - Random Agent (Unconstrained Risk BallCatch)",
      alg.RandomAgent(),
      UnconstrainedBallCatch(height=10, width=10, paddle_width=4, num_balls=4, ball_speed=1, max_misses=10, max_ticks=45),
      seed=2,
   )
   run_visual_demo(
      "Comp 3 - Approximate Q-Learning (Unconstrained Risk BallCatch)",
      bc_risk_aql,
      UnconstrainedBallCatch(height=10, width=10, paddle_width=4, num_balls=4, ball_speed=1, max_misses=10, max_ticks=45),
      seed=2,
   )


# Select which comparison demos to play:
#   1: Comparison 1 — Random vs. Tabular Q vs. Double Q (Estimation Bias)
#   2: Comparison 2 — Tabular Q vs. Approximate Q on large maps (coming next)
#   3: Comparison 3 — Approximate Q feature weights & risk/cluster trade-off (coming after)
demosToRun = [1, 2, 3]

if 1 in demosToRun:
   demo_comp1_estimation_bias()

if 2 in demosToRun:
   demo_comp2_scalability()

if 3 in demosToRun:
  demo_comp3_risk_and_weights()