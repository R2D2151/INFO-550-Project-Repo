'''
This file will contain implementations of each algorithm/agent type.
'''
import random
from collections import deque, defaultdict

class RandomAgent:
  def __str__(self):
    return "Random Agent"
  def getMove(self, problem):
    moves = problem.getLegalMoves()
    return moves[random.randrange(len(moves))]

def _bfs_distances(start, walls, height, width):
  # Compute shortest-path grid distances from start around walls using BFS
  dists = {start: 0}
  queue = deque([start])
  while queue:
    r, c = queue.popleft()
    next_d = dists[(r, c)] + 1
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
      nr, nc = r + dr, c + dc
      if 0 <= nr < height and 0 <= nc < width and (nr, nc) not in walls and (nr, nc) not in dists:
        dists[(nr, nc)] = next_d
        queue.append((nr, nc))
  return dists


def _has_corridor_los(pos1, pos2, walls):
  # True if pos1 and pos2 share the same row or column with no walls between them
  r1, c1 = pos1
  r2, c2 = pos2
  if r1 == r2:
    lo, hi = (c1, c2) if c1 <= c2 else (c2, c1)
    return all((r1, c) not in walls for c in range(lo + 1, hi))
  if c1 == c2:
    lo, hi = (r1, r2) if r1 <= r2 else (r2, r1)
    return all((r, c1) not in walls for r in range(lo + 1, hi))
  return False


def _extract_pacman_features(problem, action):
  # Extract the 12 normalized Pac-Man features from the revised proposal
  height, width = problem.height, problem.width
  max_dist = float(max(1, height + width))

  # Resolve Pac-Man's next position for this candidate action
  cur_pac = problem.pacman
  move_idx = action if isinstance(action, int) else problem.ACTIONS.index(action)
  dr, dc = problem.ACTIONS[move_idx]
  cand_pac = (cur_pac[0] + dr, cur_pac[1] + dc)
  if 0 <= cand_pac[0] < height and 0 <= cand_pac[1] < width and cand_pac not in problem.walls:
    next_pac = cand_pac
  else:
    next_pac = cur_pac

  ghost_positions = [g["position"] for g in problem.ghosts]
  steps_into_ghost = next_pac in ghost_positions

  # 3. Eats Pellet Next Move (cannot eat if stepping straight onto a ghost)
  eats_pellet = 1.0 if (not steps_into_ghost and next_pac in problem.pellets) else 0.0

  # Shortest maze distances around walls from current and candidate next positions
  cur_dists = _bfs_distances(cur_pac, problem.walls, height, width)
  next_dists = _bfs_distances(next_pac, problem.walls, height, width)

  # 2. Closest Pellet Distance, 7. Moving Toward Pellet, 11. Pellets Remaining Ratio
  rem_pellets = [p for p in problem.pellets if p != next_pac] if eats_pellet else list(problem.pellets)
  if rem_pellets:
    cur_pellet_d = min(cur_dists.get(p, max_dist) for p in problem.pellets)
    next_pellet_d = min(next_dists.get(p, max_dist) for p in rem_pellets)
    closest_pellet_dist = next_pellet_d / max_dist
    if eats_pellet:
      moving_toward_pellet = 1.0
    elif next_pellet_d < cur_pellet_d:
      moving_toward_pellet = 1.0
    elif next_pellet_d > cur_pellet_d:
      moving_toward_pellet = -1.0
    else:
      moving_toward_pellet = 0.0
  else:
    closest_pellet_dist = 0.0
    moving_toward_pellet = 1.0 if eats_pellet else 0.0

  pellets_remaining_ratio = len(rem_pellets) / float(max(1, problem.total_pellets))

  # 4. Closest Ghost Distance, 5. Ghost Danger (1-step), 6. Ghost Caution (2-step),
  # 8. Moving Toward Ghost, 12. Ghost in Same Corridor
  if ghost_positions:
    cur_ghost_d = min(cur_dists.get(gp, max_dist) for gp in ghost_positions)
    next_ghost_dists = [next_dists.get(gp, max_dist) for gp in ghost_positions]
    next_ghost_d = min(next_ghost_dists)
    closest_ghost_dist = next_ghost_d / max_dist
    ghost_danger_1_step = 1.0 if next_ghost_d <= 1 else 0.0
    ghost_caution_2_step = 1.0 if any(d == 2 for d in next_ghost_dists) else 0.0
    if next_ghost_d < cur_ghost_d:
      moving_toward_ghost = 1.0
    elif next_ghost_d > cur_ghost_d:
      moving_toward_ghost = -1.0
    else:
      moving_toward_ghost = 0.0
    ghost_in_same_corridor = 1.0 if any(_has_corridor_los(next_pac, gp, problem.walls) for gp in ghost_positions) else 0.0
  else:
    closest_ghost_dist = 1.0
    ghost_danger_1_step = 0.0
    ghost_caution_2_step = 0.0
    moving_toward_ghost = 0.0
    ghost_in_same_corridor = 0.0

  # 9. Number of Legal Exits and 10. Is Dead End
  exits = 0
  for er, ec in problem.ACTIONS:
    nr, nc = next_pac[0] + er, next_pac[1] + ec
    if 0 <= nr < height and 0 <= nc < width and (nr, nc) not in problem.walls:
      exits += 1
  num_legal_exits = exits / 4.0
  is_dead_end = 1.0 if exits <= 1 else 0.0

  return {
    "bias": 1.0,
    "closest_pellet_dist": closest_pellet_dist,
    "eats_pellet_next_move": eats_pellet,
    "closest_ghost_dist": closest_ghost_dist,
    "ghost_danger_1_step": ghost_danger_1_step,
    "ghost_caution_2_step": ghost_caution_2_step,
    "moving_toward_pellet": moving_toward_pellet,
    "moving_toward_ghost": moving_toward_ghost,
    "num_legal_exits": num_legal_exits,
    "is_dead_end": is_dead_end,
    "pellets_remaining_ratio": pellets_remaining_ratio,
    "ghost_in_same_corridor": ghost_in_same_corridor,
  }


def _paddle_edge_distance(paddle_x, paddle_width, ball_x):
  # Horizontal distance from ball_x to nearest edge of the paddle (0 if already covered)
  if paddle_x <= ball_x < paddle_x + paddle_width:
    return 0
  if ball_x < paddle_x:
    return paddle_x - ball_x
  return ball_x - (paddle_x + paddle_width - 1)


def _extract_ballcatch_features(problem, action):
  # Extract the 12 normalized Ball Catch features from the revised proposal
  width = problem.width
  max_x_dist = float(max(1, width - 1))
  max_y_dist = float(max(1, problem.paddle_y))
  pw = problem.paddle_width
  cur_px = problem.paddle_x
  dx = problem.ACTIONS[action]
  next_px = max(0, min(width - pw, cur_px + dx))

  # Sort active balls soonest-to-land / lowest (largest y) first
  ball_schedule = []
  for ball in problem.balls:
    bx = int(ball["x"])
    by = ball["y"]
    speed = ball["speed"] if ball["speed"] > 0 else 1
    t_hit = max(1, int(-(-(problem.paddle_y - by) // speed)))
    ball_schedule.append((t_hit, -by, bx, by, speed))
  ball_schedule.sort()

  # 2-5 & 8: Lowest ball distance (x, y), alignment, catch feasibility, and direction
  if ball_schedule:
    t1, _, bx1, by1, sp1 = ball_schedule[0]
    cur_d1 = _paddle_edge_distance(cur_px, pw, bx1)
    next_d1 = _paddle_edge_distance(next_px, pw, bx1)
    dist_to_lowest_ball_x = next_d1 / max_x_dist
    next_by1 = min(problem.paddle_y, by1 + sp1)
    dist_to_lowest_ball_y = max(0.0, problem.paddle_y - next_by1) / max_y_dist
    aligned_with_lowest_ball = 1.0 if next_d1 == 0 else 0.0
    can_catch_lowest_ball = 1.0 if next_d1 <= max(0, t1 - 1) else 0.0
    if next_d1 < cur_d1:
      moving_towards_lowest_ball = 1.0
    elif next_d1 > cur_d1:
      moving_towards_lowest_ball = -1.0
    else:
      moving_towards_lowest_ball = 0.0
  else:
    dist_to_lowest_ball_x = 0.0
    dist_to_lowest_ball_y = 1.0
    aligned_with_lowest_ball = 0.0
    can_catch_lowest_ball = 1.0
    moving_towards_lowest_ball = 0.0

  # 6-7: 2nd lowest ball distance (x, y) for sequential catch lookahead
  if len(ball_schedule) >= 2:
    _, _, bx2, by2, sp2 = ball_schedule[1]
    dist_to_2nd_lowest_ball_x = _paddle_edge_distance(next_px, pw, bx2) / max_x_dist
    next_by2 = min(problem.paddle_y, by2 + sp2)
    dist_to_2nd_lowest_ball_y = max(0.0, problem.paddle_y - next_by2) / max_y_dist
  else:
    dist_to_2nd_lowest_ball_x = 0.0
    dist_to_2nd_lowest_ball_y = 1.0

  # 9-10: Normalized distance from left and right walls
  max_px = float(max(1, width - pw))
  dist_to_left_wall = next_px / max_px
  dist_to_right_wall = (width - (next_px + pw)) / max_px

  # 11-12: Balls directly above paddle and average horizontal distance to all active balls
  if ball_schedule:
    above_count = sum(1 for _, _, bx, _, _ in ball_schedule if next_px <= bx < next_px + pw)
    balls_directly_above_paddle = above_count / float(max(1, problem.num_balls))
    avg_x_dist_to_all_balls = (
      sum(_paddle_edge_distance(next_px, pw, bx) for _, _, bx, _, _ in ball_schedule)
      / (len(ball_schedule) * max_x_dist)
    )
  else:
    balls_directly_above_paddle = 0.0
    avg_x_dist_to_all_balls = 0.0

  return {
    "bias": 1.0,
    "dist_to_lowest_ball_x": dist_to_lowest_ball_x,
    "dist_to_lowest_ball_y": dist_to_lowest_ball_y,
    "aligned_with_lowest_ball": aligned_with_lowest_ball,
    "can_catch_lowest_ball": can_catch_lowest_ball,
    "dist_to_2nd_lowest_ball_x": dist_to_2nd_lowest_ball_x,
    "dist_to_2nd_lowest_ball_y": dist_to_2nd_lowest_ball_y,
    "moving_towards_lowest_ball": moving_towards_lowest_ball,
    "dist_to_left_wall": dist_to_left_wall,
    "dist_to_right_wall": dist_to_right_wall,
    "balls_directly_above_paddle": balls_directly_above_paddle,
    "avg_x_dist_to_all_balls": avg_x_dist_to_all_balls,
  }


def extract_features(problem, action):
  # Check class hierarchy names so subclasses inherit the 12-feature extractors instead of falling back to {"bias": 1.0}
  class_names = {cls.__name__ for cls in type(problem).__mro__}
  if "PacMan" in class_names:
    return _extract_pacman_features(problem, action)
  if "BallCatch" in class_names:
    return _extract_ballcatch_features(problem, action)
  return {"bias": 1.0}


def get_state_key(problem):
  # Convert a problem's 2D grid state into a fast hashable key for Q-tables
  state = problem.state
  if hasattr(state, "tobytes"):
    return (state.shape, state.tobytes())
  return tuple(tuple(row) for row in state)


class BaseRLAgent:
  # Shared reinforcement learning base class for Tabular Q, Double Q, and Approximate Q
  def __init__(self, alpha=0.1, gamma=0.95, epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995):
    self.alpha = alpha
    self.gamma = gamma
    self.initial_epsilon = epsilon
    self.epsilon = epsilon
    self.epsilon_min = epsilon_min
    self.epsilon_decay = epsilon_decay
    self.train_mode = True
    self.visited_states = set()
    self.history = {
      "rewards": [],
      "discounted_returns": [],
      "scores": [],
      "wins": [],
      "ticks": [],
      "start_q_values": [],
      "states_visited": [],
    }

  def set_eval_mode(self):
    # Disable epsilon exploration during evaluation or visual demos
    self.train_mode = False

  def set_train_mode(self):
    self.train_mode = True

  def get_q_value(self, problem, state_key, action):
    raise NotImplementedError

  def before_step(self, problem, state_key, action):
    # Hook called before doMove() so Approximate Q-Learning can snapshot features of (s, a)
    return None

  def update(self, problem, state_key, action, reward, next_state_key, next_legal_moves, done, pre_step_context=None):
    raise NotImplementedError

  def get_max_q_value(self, problem, state_key, legal_moves):
    if not legal_moves:
      return 0.0
    return max(self.get_q_value(problem, state_key, a) for a in legal_moves)

  def get_best_action(self, problem, state_key, legal_moves):
    # Break Q-value ties randomly so early zero-initialized tables do not bias toward action 0
    q_vals = [self.get_q_value(problem, state_key, a) for a in legal_moves]
    max_q = max(q_vals)
    best_actions = [a for a, q in zip(legal_moves, q_vals) if q == max_q]
    return random.choice(best_actions)

  def getMove(self, problem):
    # Epsilon-greedy action selection compatible with Game.playGame()
    legal_moves = problem.getLegalMoves()
    if not legal_moves:
      return None
    if self.train_mode and random.random() < self.epsilon:
      return random.choice(legal_moves)
    return self.get_best_action(problem, get_state_key(problem), legal_moves)

  def train(self, problem, episodes=1000, reset_epsilon=False):
    # Run training episodes directly on the environment and record learning/bias metrics
    self.set_train_mode()
    if reset_epsilon:
      self.epsilon = self.initial_epsilon

    for _ in range(episodes):
      problem.reset()
      state_key = get_state_key(problem)
      self.visited_states.add(state_key)

      # Record start-state max Q(s_0, a) for overestimation bias tracking
      init_moves = problem.getLegalMoves()
      start_q = self.get_max_q_value(problem, state_key, init_moves)

      ep_reward = 0.0
      ep_discounted = 0.0
      discount = 1.0

      while not problem.isTerminal():
        action = self.getMove(problem)
        pre_ctx = self.before_step(problem, state_key, action)
        problem.doMove(action)

        reward = getattr(problem, "last_reward", 0.0)
        done = problem.isTerminal()
        next_state_key = get_state_key(problem)
        self.visited_states.add(next_state_key)
        next_legal_moves = [] if done else problem.getLegalMoves()

        self.update(problem, state_key, action, reward, next_state_key, next_legal_moves, done, pre_ctx)

        ep_reward += reward
        ep_discounted += discount * reward
        discount *= self.gamma
        state_key = next_state_key

      self.history["rewards"].append(ep_reward)
      self.history["discounted_returns"].append(ep_discounted)
      self.history["scores"].append(getattr(problem, "score", 0))
      self.history["wins"].append(1 if problem.getWinner() == 0 else 0)
      self.history["ticks"].append(getattr(problem, "ticks", 0))
      self.history["start_q_values"].append(start_q)
      self.history["states_visited"].append(len(self.visited_states))

      # Decay exploration rate after each episode
      self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    return self.history

class TabularQLearningAgent(BaseRLAgent):
  # Standard tabular Q-learning storing Q(s, a) explicitly in a dictionary
  def __init__(self, alpha=0.2, gamma=0.95, epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995):
    super().__init__(alpha=alpha, gamma=gamma, epsilon=epsilon, epsilon_min=epsilon_min, epsilon_decay=epsilon_decay)
    self.q_table = defaultdict(float)

  def __str__(self):
    return "Tabular Q-Learning Agent"

  def get_q_value(self, problem, state_key, action):
    return self.q_table[(state_key, action)]

  def update(self, problem, state_key, action, reward, next_state_key, next_legal_moves, done, pre_step_context=None):
    current_q = self.q_table[(state_key, action)]
    if done or not next_legal_moves:
      target = reward
    else:
      max_next_q = max(self.q_table[(next_state_key, a)] for a in next_legal_moves)
      target = reward + self.gamma * max_next_q
    self.q_table[(state_key, action)] = current_q + self.alpha * (target - current_q)

  def get_table_size(self):
    # Return (unique states visited, total (state, action) Q-table entries)
    return len(self.visited_states), len(self.q_table)


class DoubleQLearningAgent(BaseRLAgent):
  # Double Q-learning using two Q-tables (Q_a, Q_b) to reduce maximization bias
  def __init__(self, alpha=0.2, gamma=0.95, epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995):
    super().__init__(alpha=alpha, gamma=gamma, epsilon=epsilon, epsilon_min=epsilon_min, epsilon_decay=epsilon_decay)
    self.q_a = defaultdict(float)
    self.q_b = defaultdict(float)

  def __str__(self):
    return "Double Q-Learning Agent"

  def get_q_value(self, problem, state_key, action):
    # Average both tables so start-state Q estimates stay on the same scale as Tabular Q and returns
    return 0.5 * (self.q_a[(state_key, action)] + self.q_b[(state_key, action)])

  def _best_action_for_table(self, q_table, state_key, legal_moves):
    # Pick greedy action from a single table with random tie-breaking
    q_vals = [q_table[(state_key, a)] for a in legal_moves]
    max_q = max(q_vals)
    best_actions = [a for a, q in zip(legal_moves, q_vals) if q == max_q]
    return random.choice(best_actions)

  def update(self, problem, state_key, action, reward, next_state_key, next_legal_moves, done, pre_step_context=None):
    # Randomly update Q_a or Q_b with equal probability, decoupling action selection from value estimation
    if random.random() < 0.5:
      current_q = self.q_a[(state_key, action)]
      if done or not next_legal_moves:
        target = reward
      else:
        best_next = self._best_action_for_table(self.q_a, next_state_key, next_legal_moves)
        target = reward + self.gamma * self.q_b[(next_state_key, best_next)]
      self.q_a[(state_key, action)] = current_q + self.alpha * (target - current_q)
    else:
      current_q = self.q_b[(state_key, action)]
      if done or not next_legal_moves:
        target = reward
      else:
        best_next = self._best_action_for_table(self.q_b, next_state_key, next_legal_moves)
        target = reward + self.gamma * self.q_a[(next_state_key, best_next)]
      self.q_b[(state_key, action)] = current_q + self.alpha * (target - current_q)

  def get_table_size(self):
    # Return (unique states visited, unique (state, action) keys stored across both tables)
    return len(self.visited_states), len(set(self.q_a.keys()) | set(self.q_b.keys()))


class ApproximateQLearningAgent(BaseRLAgent):
  # Linear Approximate Q-learning: Q(s, a) = sum_k w_k * f_k(s, a)
  # Uses a smaller default alpha (0.01) and weight clipping to prevent off-policy linear divergence
  def __init__(self, alpha=0.01, gamma=0.95, epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995, weight_clip=100.0):
    super().__init__(alpha=alpha, gamma=gamma, epsilon=epsilon, epsilon_min=epsilon_min, epsilon_decay=epsilon_decay)
    self.weights = defaultdict(float)
    self.weight_clip = weight_clip

  def __str__(self):
    return "Approximate Q-Learning Agent"

  def _dot(self, features):
    return sum(self.weights[k] * v for k, v in features.items())

  def get_q_value(self, problem, state_key, action):
    features = extract_features(problem, action)
    return self._dot(features)

  def before_step(self, problem, state_key, action):
    # Snapshot feature vector f(s, a) before doMove() mutates the environment into s'
    return extract_features(problem, action)

  def update(self, problem, state_key, action, reward, next_state_key, next_legal_moves, done, pre_step_context=None):
    features = pre_step_context if pre_step_context is not None else extract_features(problem, action)
    current_q = self._dot(features)
    if done or not next_legal_moves:
      target = reward
    else:
      max_next_q = self.get_max_q_value(problem, next_state_key, next_legal_moves)
      target = reward + self.gamma * max_next_q

    td_error = target - current_q
    for k, v in features.items():
      new_w = self.weights[k] + self.alpha * td_error * v
      if self.weight_clip is not None:
        new_w = max(-self.weight_clip, min(self.weight_clip, new_w))
      self.weights[k] = new_w

  def get_weights(self):
    # Return a plain dict copy of learned feature weights for analysis and plotting
    return dict(self.weights)