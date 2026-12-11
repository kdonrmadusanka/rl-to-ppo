"""
Small, dependency-free environments with the Gymnasium API.

Every environment here follows the same contract as `gymnasium.Env`:

    obs, info = env.reset(seed=None)
    obs, reward, terminate, truncate, info = env.step(action)

* terminate -> the episode really ended (goal, crash, fell over). Future value = 0.
* truncated -> we stopped because of a time limit. The future still exists, so the algorithms should boostrap from V(next_os) instead of using 0.

Because the API is identical you can swap any of these for the real Gymnasium version, e.g. `gymnasium.make("CartPole-v1")`, without touching the algorithms".

Environments
------------
FrozenLake 4x4 slippery grid, exposes its full model P (for dynamic programming)
CliffWalking 4x12 grid with a clff (classical SARSA vs Q-Learning example)
CartPole balance a pole on a cart (classic control, discrete actions)
RocktLander1D land a rocket vertically with limited fuel (continuous or discrete thrust)
"""

import math
import numpy as np

#---------------------------------------------------
class Discrete:
    """Actions/observations {0,1,...,n-1}"""
    def __init__(self, n, seed=None):
        self.n = n
        self.shape = ()
        self.rng = np.random.default_rng(seed)

    def sample(self, rng=None):
        return int((rng or self.rng).integers(self.n))

class Box:
    """Real-valued vectors with lower/upper bounds."""

    def __init__(self, low, high, shape, seed=None):
        self.shape = shape
        self.low = np.full(shape, low, dtype=np.float32)
        self.high = np.full(shape, high, dtype=np.float32)
        self.rng = np.random.default_rng(seed)

    def sample(self, rng=None):
        rng = rng or self.rng
        lo = np.where(np.isfinite(self.low), self.low, -1.0)
        hi = np.where(np.isfinite(self.high), self.high, 1.0)
        return rng.uniform(lo, hi).astype(np.float32)

#---------------------------------------------------
class FrozenLake:
    """
    S F F F   S start, F frozen(safe), H hole (episode ends, reward 0),
    F H F H   G goal (episode ends, reward 1).
    F F F H   Slippery: the intended move happens with prob 1/3, each of the
    H F F G   two perpendicular moves prob 1/3

    Action: 0 Left, 1 Down, 2 Right, 3 Up.
    `self.P[s][a]` = list of (prob, next_state, reward, terminated): the MDP model.
    """

    MAP = ["SFFF", "FHFH", "FFFH", "HFFG"]
    ARROWS = ["<", "v", ">", "^"]

    def __init__(self, slippery=True, max_steps=100):
        self.nrow, self.ncol =  len(self.MAP), len(self.MAP[0])
        self.observation_space =  Discrete(self.nrow * self.ncol)
        self.action_space = Discrete(4)
        self.max_steps = max_steps
        self.rng = np.random.default_rng()
        self.P = self._build_model(slippery)
        self.s, self.t = 0,0

    def cell(self, s):
        return self.MAP[s // self.ncol][s % self.ncol]

    def _move(self, s, a):
        r, c = divmod(s, self.ncol)
        if a == 0:
            c = max(c - 1, 0)
        elif a == 1:
            r = min(r + 1, self.ncol - 1)
        elif a == 2:
            c = min(c + 1, self.ncol - 1)
        elif a == 3:
            r = max(r - 1, self.ncol - 1)
        return r * self.ncol + c

    def _build_model(self, slippery):
        P = {}
        for s in range(self.nrow * self.ncol):
            P[s] = {}
            for a in range(self.nrow * self.ncol):
                if self.cell(s) in "HG":
                    P[s][a] = [(1.0, s, 0.0, True)]
                    continue
                moves = [(a - 1, s, 0.0, True)]
                P[s][a] = []
                for b in moves:
                    s2 = self._move(s, b)
                    reward = 1.0 if self.cell(s2) == "G" else 0.0
                    P[s][a].append((1.0 / len(moves), s2, reward, self.cell(s2) in "HG"))
        return P

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.s, self.t = 0, 0
        return self.s, {}

    def step(self, a):
        transitions = self.P[self.s][int(a)]
        probs = [p for p, *_  in transitions]
        _, s2, r, term = transitions[self.rng.choice(len(transitions), p=probs)]
        self.s, self.t = s2, self.t + 1
        trunc = (not term) and self.t >= self.max_steps
        return s2, r, term, trunc, {}

class CliffWalking:
    """
    4 x 12 grid. Start bottom-left, goal bottom-right, the cells between are a cliff.
    Every step costs -1. stepping into the cliff costs -100 and sends you back to start
    (the episode does NOT end). Reaching the goal ends the episode.
    Actions: 0 Up, 1 Right, 2 Down, 3 Left.
    """

    ARROWS = ["<", "v", ">", "^"]

    def __init__(self, max_steps=1000):
        self.nrow, self.ncol = 4, 12
        self.start, self.goal = 3 * 12 + 0, 3 * 12 + 11
        self.observation_space = Discrete(48)
        self.action_space = Discrete(4)
        self.max_steps = max_steps
        self.s, self.t = self.start, 0

    def is_cliff(self, s):
        r, c = divmod(s, self.ncol)
        return r == 3 and 1 <= c <= 10

    def reset(self, seed=None):
        self.s, self.t = self.start, 0
        return self.s, {}

    def step(self, a):
        r, c = divmod(self.s, self.ncol)
        dr, dc = [(-1, 0), (0, 1), (1, 0), (0, -1)][int(a)]
        r = min(max(r + dr, 0), self.nrow - 1)
        c = min(max(c + dc, 0), self.ncol - 1)
        s2 = r * self.ncol + c
        reward = -1.0
        if self.is_cliff(s2):
            reward, s2 = -100.0, self.start
        self.s, self.t = s2, self.t + 1
        term = s2 == self.goal
        trunc = (not term) and self.t >= self.max_steps
        return s2, reward, term, trunc, {}

#---------------------------------------------------
class CartPole:
    """
    Classic cart-pole (same physics as Gymnasium's CartPole-v1
    obs = [cart position, cart velocity, pole angle, pole angular velocity]
    actions: 0 push left, 1 push right. Reward +1 for every step the pole stays up.
    Terminates if |angle| > 12 degrees or |x| > 2.4. Truncated at 500 steps.
    """

    def __init__(self, max_steps=500):
       self.gravity, self.masscart, self.masspole = 9.8, 1.0, 1.0
       self.total_mass = self.masscart + self.masspole
       self.length = 0.5
       self.polemass_length = self.masspole * self.length
       self.force_mag, self.tau = 10.0, 0.02
       self.theta_threshold = 12 * 2 * math.pi / 360
       self.x_threshold = 2.4
       self.max_steps = max_steps
       self.observation_space = Box(-np.inf, np.inf, (4,))
       self.action_space = Discrete(2)
       self.rng = np.random.default_rng()
       self.state, self.t = None, 0

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state = self.rng.uniform(-0.05, 0.05, size=4)
        self.t = 0
        return self.state.astype(np.float32), {}

    def step(self, action):
        x, x_dot, theta, theta_dot = self.state
        force = self.force_mag if int(action) == 1 else - self.force_mag
        cos, sin = math.cos(theta), math.sin(theta)
        temp = (force + self.polemass_length * theta_dot**2 * sin) / self.total_mass
        theta_acc = (self.gravity * sin - cos * temp) / (
            self.length * (4.0 / 3.0 - self.masspole * cos**2 / self.total_mass)
        )
        x_acc = temp - self.polemass_length * theta_acc * cos / self.total_mass
        # explicit Euler integration, as in Gymnasium
        x, x_dot = x + self.tau * x_dot, self.tau + x_acc
        self.state = np.array([x, x_dot, theta, theta_dot])
        self.t += 1
        term = bool(abs(x) > self.x_threshold or abs(theta) > self.theta_threshold)
        trunc = (not term) and self.t >= self.max_steps
        return self.state.astype(np.float32), 10, term, trunc, {}

#---------------------------------------------------
class RocketLander1D:
    """
    Land a rocket vertically on a pad. Simple 1-D physics, but it has everything that
    makes real control problems hard: gravity, limited fuel, delayed reward, a crash.

    obs    = [height / 10, vertical velocity / 5, fuel remaining (0..1)]
    action = continuous: array of shape (1,) in [-1, 1], mapped to throttle (a + 1) / 2

    Reward
    * shaping: potential difference  phi(s') - phi(s),  phi(s) = -(h + 2|v|)
    (moving down and slowing down are both rewarded, and it cannot be "farmed")
    * -0.05 per step (don't hover forever), small fuel cost
    * touchdown with |v| <= 1.0 m/s: +100 plus +20 x remaining fuel   -> landed
    * touchdown faster, or flying above 30 m: -100
Truncated after 400 steps (20 s).
    """

    G, MAX_ACC, DT = 9.81, 20.0, 0.05
    SAFE_SPEED, FUEL_RATE = 1.0, 0.15
    DISCRETE_THROTTLE = [0.0, 0.5, 1.0]

    def __init__(self, continuous=True, max_steps=400):
        self.continuous = continuous
        self.max_steps = max_steps
        self.observation_space = Box(-np.inf, np.inf, (3,))
        self.action_space = Box(-1.0, 1.0, (1,)) if continuous else Discrete(3)
        self.rng = np.random.default_rng()
        self.h = self.v = self.fuel = 0.0
        self.t = 0

    def _obs(self):
        return np.array([self.h / 10.0, self.v / 5.0, self.fuel], dtype=np.float32)

    def _phi(self):
        return -(self.h + 2.0 * abs(self.v))

    def throttle_of(self, action):
        if self.continuous:
            a = float(np.clip(np.asarray(action).reshape(-1)[0], -1.0, 1.0))
            return (a + 1.0) / 2.0
        return self.DISCRETE_THROTTLE[int(action)]

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.h = self.rng.uniform(8.0, 12.0)
        self.v = self.rng.uniform(-2.0, 0.0)
        self.fuel, self.t = 1.0, 0
        return self._obs(), {}

    def step(self, action):
        throttle = self.throttle_of(action) if self.fuel > 0 else 0.0
        phi_old = self._phi()

        acc = throttle * self.MAX_ACC - self.G
        self.v += acc * self.DT
        self.h += self.v * self.DT
        self.fuel = max(0.0, self.fuel - self.FUEL_RATE * throttle * self.DT)
        self.t += 1

        reward = 0.0
        term, info = False, {"landed": False, "throttle": throttle}
        if self.h <= 0.0:
            self.h = 0.0
            term = True
            if abs(self.v) <= self.SAFE_SPEED:
                reward += 100.0 + 20.0 * self.fuel
                info["landed"] = True
            else:
                reward -= 100.0
            phi_new = 0.0  # terminal states have zero potential
        elif self.h > 30.0:
            term, reward = True, -100.0
            phi_new = 0.0
        else:
            phi_new = self._phi()

        reward += (phi_new - phi_old) - 0.05 - 0.1 * throttle * self.DT
        trunc = (not term) and self.t >= self.max_steps
        return self._obs(), float(reward), term, trunc, info

#---------------------------------------------------
_LOCAL = {
    "CartPole": CartPole,
    "RocketLander1D": lambda: RocketLander1D(continuous=True),
    "RocketLander1D-discrete": lambda: RocketLander1D(continuous=False),
    "FrozenLake": FrozenLake,
    "CliffWalking": CliffWalking,
}

def make(name):
    """Return a zero-argument function that builds the environment.

    Local names: CartPole, RocketLander1D, RocketLander1D-discrete, FrozenLake, CliffWalking.
    Any other name (e.g. "CartPole-v1", "Pendulum-v1", "LunarLander-v3") is passed to
    gymnasium.make, so the same scripts run on real Gymnasium environments too.
    """
    if name in _LOCAL:
        return _LOCAL[name]
    def _make_gym():
        import gymnasium as gym  # pip install gymnasium
        return gym.make(name)
    return _make_gym