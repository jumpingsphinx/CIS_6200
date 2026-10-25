"""
Toy state-tracking task + exact Bayes verifier (forward filter).

World:
  - Arrangement of n items (a permutation). Starts at `start`.
  - At each step t=0..H-1 a hidden mode m_t in {0,1} follows a 2-state Markov
    chain. The true arrangement is updated by SWAPS[m_t].
  - A noisy hint h_t reports m_t: equals m_t w.p. 1-eps_hint, else flipped.
  - The agent sees start + hints, must track the true arrangement.

The only uncertainty is over the mode sequence. Because the two swaps need
not commute, a wrong mode call early cannot generally be undone later -> an
early error poisons downstream, which is the property the credit-scheme
experiment needs.

The forward filter gives the EXACT posterior over (arrangement, mode) given
hints, i.e. the Bayes-optimal verifier. test_task.py checks it against
brute-force enumeration.
"""
import itertools
import numpy as np


def cayley_distance(p, q):
    """Min number of transpositions to turn arrangement p into q."""
    n = len(p)
    pindex = {v: i for i, v in enumerate(p)}
    rho = [pindex[q[i]] for i in range(n)]
    seen = [False] * n
    cycles = 0
    for i in range(n):
        if not seen[i]:
            cycles += 1
            j = i
            while not seen[j]:
                seen[j] = True
                j = rho[j]
    return n - cycles


class Task:
    def __init__(self, n_items=4, swaps=((0, 1), (1, 2)),
                 P=((0.8, 0.2), (0.2, 0.8)), eps_hint=0.2,
                 start=None, seed=0):
        self.n = n_items
        self.swaps = [tuple(s) for s in swaps]
        self.P = np.asarray(P, float)
        self.eps_hint = float(eps_hint)
        self.start = tuple(range(n_items)) if start is None else tuple(start)
        self.rng = np.random.default_rng(seed)

        self.states = list(itertools.permutations(range(n_items)))
        self.idx = {s: i for i, s in enumerate(self.states)}
        self.S = len(self.states)
        # swap_idx[m][s] = index of the arrangement you get by applying SWAPS[m]
        # to states[s]. Lets the filter and the rollout move mass by indexing.
        self.swap_idx = [
            np.array([self.idx[self._apply(s, m)] for s in self.states])
            for m in range(2)
        ]

    def _apply(self, arr, mode):
        i, j = self.swaps[mode]
        a = list(arr)
        a[i], a[j] = a[j], a[i]
        return tuple(a)

    def _emit(self, h, m):
        return (1 - self.eps_hint) if h == m else self.eps_hint

    def sample_episode(self, H):
        m = np.empty(H, int)
        h = np.empty(H, int)
        a_idx = np.empty(H, int)
        cur = self.idx[self.start]
        m[0] = self.rng.integers(2)
        for t in range(H):
            if t > 0:
                m[t] = self.rng.choice(2, p=self.P[m[t - 1]])
            cur = self.swap_idx[m[t]][cur]
            a_idx[t] = cur
            h[t] = m[t] if self.rng.random() > self.eps_hint else 1 - m[t]
        return {"m": m, "h": h, "a": a_idx, "H": H}

    def forward_filter(self, h):
        """Exact posteriors given hints h[0..H-1].

        Returns:
          post_mode: [H,2]  P(m_t | h_{0:t})
          post_arr:  [H,S]  P(a_t | h_{0:t})
        """
        H = len(h)
        S = self.S
        bel = np.zeros((S, 2))               # joint P(arrangement, mode)
        for m0 in range(2):
            a0 = self.swap_idx[m0][self.idx[self.start]]
            bel[a0, m0] += 0.5 * self._emit(h[0], m0)
        bel /= bel.sum()
        post_mode = [bel.sum(0)]
        post_arr = [bel.sum(1)]
        for t in range(1, H):
            nb = np.zeros((S, 2))
            for mp in range(2):
                inflow = bel @ self.P[:, mp]      # [S]  sum_m bel[s,m]*P[m,mp]
                contrib = inflow * self._emit(h[t], mp)
                np.add.at(nb[:, mp], self.swap_idx[mp], contrib)
            bel = nb / nb.sum()
            post_mode.append(bel.sum(0))
            post_arr.append(bel.sum(1))
        return np.array(post_mode), np.array(post_arr)
