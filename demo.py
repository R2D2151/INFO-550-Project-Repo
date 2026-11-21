import problems as prb
import algorithms as alg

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
        "#.#G#",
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
pacman_env = prb.PacMan(layout=MEDIUM_LAYOUT, max_idle_ticks=30, max_ticks=50)  # Small layout for algorithms
game = prb.Game(pacman_env, pZero=alg.RandomAgent(), verbose=True)
game.playGame()

# pacman_env = prb.PacMan(layout = DEBUG_LAYOUT, max_idle_ticks=30, max_ticks=50)
# game = prb.Game(pacman_env, pZero=alg.RandomAgent(), verbose=True)
# game.playGame()

# catch_env = prb.BallCatch(height=10, width=10, paddle_width=5, num_balls=5,ball_speed=1, max_misses=5, max_ticks=100)
# game = prb.Game(catch_env, pZero=alg.RandomAgent(), verbose=True)
# game.playGame()

# catch_env = prb.BallCatch(height=20, width=20, paddle_width=10, num_balls=8,ball_speed=1, max_misses=8, max_ticks=100)
# game = prb.Game(catch_env, pZero=alg.RandomAgent(), verbose=True)
# game.playGame()

# catch_env = prb.BallCatch(height=15, width=20, paddle_width=10, num_balls=8,ball_speed=1, max_misses=8, max_ticks=100)
# game = prb.Game(catch_env, pZero=alg.RandomAgent(), verbose=True)
# game.playGame()

catch_env = prb.BallCatch(height=6, width=6, paddle_width=2, num_balls=1, ball_speed=1, max_misses=3, max_ticks=50) #Small table environment
game = prb.Game(catch_env, pZero=alg.RandomAgent(), verbose=True)
game.playGame()
