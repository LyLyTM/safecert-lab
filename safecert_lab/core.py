"""Chi phi chung nhan chinh sach dung co kiem soat rui ro.

Mo phong do choi cua Wu & Rus, "Safe but Not Certified: The Calibration
Cost of a Risk-Controlled Stopping Policy" (arXiv:2612.26192).

Chinh sach dung: tra loi voi xac suat bao phu C, sai voi xac suat R
(cho dieu kien da tra loi). An toan khi R <= alpha va C >= gamma.
Kiem dinh chung nhan voi muc tu choi sai delta. Thong tin moi ca:

    I_R = C * kl(R || alpha),  I_C = kl(C || gamma),  I_min = min(I_R, I_C)

Thoi gian chung nhan trung binh toi uu ~ log(1/delta) / I_min.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass


# ---------------------------------------------------------------- kl / info
def kl(p: float, q: float) -> float:
    """Bernoulli relative entropy kl(p||q), quy uoc 0 log 0 = 0."""
    if p < 0.0 or p > 1.0 or q < 0.0 or q > 1.0:
        raise ValueError("p, q phai trong [0,1]")
    out = 0.0
    if p > 0.0:
        if q == 0.0:
            return math.inf
        out += p * math.log(p / q)
    if p < 1.0:
        if q == 1.0:
            return math.inf
        out += (1.0 - p) * math.log((1.0 - p) / (1.0 - q))
    return out


@dataclass(frozen=True)
class Policy:
    """Chinh sach dung xac dinh: bao phu C, rui ro chon loc R, chi phi."""

    R: float
    C: float
    cost: float = 0.0
    name: str = ""

    def safe(self, alpha: float, gamma: float) -> bool:
        return self.C > 0.0 and self.R <= alpha and self.C >= gamma

    def interior(self, alpha: float, gamma: float) -> bool:
        return 0.0 < self.R < alpha and gamma < self.C < 1.0


def info_rates(R: float, C: float, alpha: float, gamma: float) -> tuple[float, float, float]:
    """(I_R, I_C, I_min). Ngoai vung an toan tra 0 cho phia bi vi pham."""
    i_r = C * kl(R, alpha) if R < alpha else 0.0
    i_c = kl(C, gamma) if C > gamma else 0.0
    return i_r, i_c, min(i_r, i_c)


def first_order_mean(R: float, C: float, alpha: float, gamma: float, delta: float) -> float:
    i_min = info_rates(R, C, alpha, gamma)[2]
    if i_min <= 0.0:
        return math.inf
    return math.log(1.0 / delta) / i_min


def margin_approx(R: float, C: float, alpha: float, gamma: float) -> tuple[float, float]:
    """Xap xi bac hai Corollary 4.1(b) cho I_R, I_C khi bien nho."""
    i_r = C * (alpha - R) ** 2 / (2.0 * alpha * (1.0 - alpha))
    i_c = (C - gamma) ** 2 / (2.0 * gamma * (1.0 - gamma))
    return i_r, i_c


def required_margins(I0: float, C: float, alpha: float, gamma: float) -> tuple[float, float]:
    """Bien can thiet (alpha-R, C-gamma) de I_min >= I0, xap xi bac hai."""
    m_r = math.sqrt(2.0 * alpha * (1.0 - alpha) * I0 / C)
    m_c = math.sqrt(2.0 * gamma * (1.0 - gamma) * I0)
    return m_r, m_c


def power_bound_n(I_min: float, beta: float, delta: float) -> float:
    """Can duoi n tu Theorem 3.1(c): n I_min >= kl(1-beta || delta)."""
    if I_min <= 0.0:
        return math.inf
    return kl(1.0 - beta, delta) / I_min


# ---------------------------------------------------------------- binomial
from functools import lru_cache


@lru_cache(maxsize=128)
def _binom_pmf_array(n: int, p: float) -> tuple:
    if p <= 0.0:
        return tuple(1.0 if k == 0 else 0.0 for k in range(n + 1))
    if p >= 1.0:
        return tuple(1.0 if k == n else 0.0 for k in range(n + 1))
    # bat dau tu mode de tranh underflow, di hai phia bang de quy ti le
    mode = min(n, int((n + 1) * p))
    arr = [0.0] * (n + 1)
    arr[mode] = math.exp(binom_logpmf(n, p, mode))
    for k in range(mode, n):
        arr[k + 1] = arr[k] * (n - k) / (k + 1) * p / (1.0 - p)
    for k in range(mode, 0, -1):
        arr[k - 1] = arr[k] * k / (n - k + 1) * (1.0 - p) / p
    s = sum(arr)
    return tuple(v / s for v in arr)


@lru_cache(maxsize=128)
def _binom_cdf_array(n: int, p: float) -> tuple:
    out = []
    acc = 0.0
    for v in _binom_pmf_array(n, p):
        acc += v
        out.append(min(1.0, acc))
    return tuple(out)


def binom_logpmf(n: int, p: float, k: int) -> float:
    if k < 0 or k > n:
        return -math.inf
    if p <= 0.0:
        return 0.0 if k == 0 else -math.inf
    if p >= 1.0:
        return 0.0 if k == n else -math.inf
    return (
        math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
        + k * math.log(p) + (n - k) * math.log(1.0 - p)
    )


def binom_pmf(n: int, p: float, k: int) -> float:
    if k < 0 or k > n:
        return 0.0
    return _binom_pmf_array(n, p)[k]


def binom_cdf(n: int, p: float, k: int) -> float:
    """P(Bin(n,p) <= k)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return _binom_cdf_array(n, p)[k]


def binom_sf(n: int, p: float, k: int) -> float:
    """P(Bin(n,p) >= k)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return 1.0 - _binom_cdf_array(n, p)[k - 1]


# ------------------------------------------------------- kiem dinh mot lan
def exact_thresholds(n: int, alpha: float, gamma: float, delta: float):
    """Nguong kiem dinh chinh xac: can M >= m_min va E <= e_max[M].

    e_max[m] = -1 neu khong co E nao dat p_R <= delta (ke ca E=0).
    """
    m_min = n + 1
    for m in range(n + 1):
        if binom_sf(n, gamma, m) <= delta:
            m_min = m
            break
    e_max = []
    for m in range(n + 1):
        e = -1
        # p_R tang theo E; tim E lon nhat con <= delta
        lo, hi = -1, m
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if binom_cdf(m, alpha, mid) <= delta:
                lo = mid
            else:
                hi = mid
        e = lo
        e_max.append(e)
    return m_min, e_max


def _power_over_me(n: int, R: float, C: float, accept) -> float:
    """Xac suat chap nhan chinh xac: M~Bin(n,C), E|M~Bin(M,R)."""
    total = 0.0
    for m in range(n + 1):
        pm = binom_pmf(n, C, m)
        if pm == 0.0:
            continue
        inner = 0.0
        for e in range(m + 1):
            if accept(m, e):
                inner += binom_pmf(m, R, e)
        total += pm * inner
    return total


def _power_thresholds(n: int, R: float, C: float, m_min: int, e_max: list) -> float:
    total = 0.0
    pm = _binom_pmf_array(n, C)
    for m in range(max(m_min, 0), n + 1):
        if pm[m] == 0.0 or e_max[m] < 0:
            continue
        total += pm[m] * binom_cdf(m, R, min(e_max[m], m))
    return total


def exact_power(n: int, R: float, C: float, alpha: float, gamma: float, delta: float) -> float:
    m_min, e_max = exact_thresholds(n, alpha, gamma, delta)
    return _power_thresholds(n, R, C, m_min, e_max)


def _e_max_by_predicate(n: int, pred) -> list:
    """pred(m, e) don dieu giam theo e: tim e_max[m] bang nhi phan."""
    out = []
    for m in range(n + 1):
        lo, hi = -1, m + 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if pred(m, mid):
                lo = mid
            else:
                hi = mid
        out.append(lo)
    return out


def hb_pvalue_risk(n: int, m: int, e: int, alpha: float) -> float:
    """p-value Hoeffding-Bentkus cho loss l = W - alpha D + alpha."""
    lhat = ((n - m) * alpha + e) / n
    if lhat >= alpha:
        return 1.0
    return min(
        math.exp(-n * kl(lhat, alpha)),
        math.e * binom_cdf(n, alpha, math.ceil(n * lhat)),
    )


def hb_pvalue_cov(n: int, m: int, gamma: float) -> float:
    """HB cho loss 1-D, nguong 1-gamma."""
    lhat = 1.0 - m / n
    thr = 1.0 - gamma
    if lhat >= thr:
        return 1.0
    return min(
        math.exp(-n * kl(lhat, thr)),
        math.e * binom_cdf(n, thr, math.ceil(n * lhat)),
    )


def hb_power(n: int, R: float, C: float, alpha: float, gamma: float, delta: float) -> float:
    e_max = _e_max_by_predicate(
        n, lambda m, e: hb_pvalue_risk(n, m, e, alpha) <= delta
        and hb_pvalue_cov(n, m, gamma) <= delta)
    return _power_thresholds(n, R, C, 0, e_max)


def hoeffding_power(n: int, R: float, C: float, alpha: float, gamma: float, delta: float) -> float:
    def accept(m: int, e: int) -> bool:
        lhat = ((n - m) * alpha + e) / n
        p_r = math.exp(-2.0 * n * max(0.0, alpha - lhat) ** 2)
        p_c = math.exp(-2.0 * n * max(0.0, m / n - gamma) ** 2)
        return p_r <= delta and p_c <= delta

    e_max = _e_max_by_predicate(n, accept)
    return _power_thresholds(n, R, C, 0, e_max)


def n_for_power(power_fn, target: float, lo: int = 10, hi: int = 20000) -> int:
    """n nho nhat dat luc >= target: quet tho buoc ~n/50 roi tinh lai
    tung n trong khoang cuoi (luc mot-lan khong don dieu tuyet doi,
    nen ket qua la n dau tien trong khoang tinh dat muc tieu)."""
    if power_fn(lo) >= target:
        return lo
    n = lo
    while n <= hi:
        step = max(1, n // 50)
        nxt = n + step
        if power_fn(nxt) >= target:
            for m in range(n + 1, nxt + 1):
                if power_fn(m) >= target:
                    return m
            return nxt
        n = nxt
    return -1


def hb_rate(R: float, C: float, alpha: float) -> float:
    """Toc do HB phia rui ro: kl(lbar || alpha), lbar=(1-C)alpha + C R."""
    lbar = (1.0 - C) * alpha + C * R
    return kl(lbar, alpha) if lbar < alpha else 0.0


def hoeffding_rate(R: float, C: float, alpha: float) -> float:
    return 2.0 * C * C * (alpha - R) ** 2


# ---------------------------------------------------------------- betting
def kelly_bets(R: float, C: float, alpha: float, gamma: float) -> tuple[float, float]:
    lam = (alpha - R) / (alpha * (1.0 - alpha))
    mu = (C - gamma) / (gamma * (1.0 - gamma))
    return lam, mu


def growth_risk(lam: float, R: float, C: float, alpha: float) -> float:
    """E log(1 + lam(alpha D - W)) duoi luat that (D,W)."""
    p_corr = C * (1.0 - R)
    p_wrong = C * R
    p_def = 1.0 - C
    return (
        p_corr * math.log(1.0 + lam * alpha)
        + p_wrong * math.log(1.0 - lam * (1.0 - alpha))
        + p_def * math.log(1.0)
    )


def growth_cov(mu: float, C: float, gamma: float) -> float:
    return C * math.log(1.0 + mu * (1.0 - gamma)) + (1.0 - C) * math.log(1.0 - mu * gamma)


def simulate_betting(
    R: float, C: float, alpha: float, gamma: float, delta: float,
    runs: int, rng: random.Random, deadline: int | None = None,
    bets: str = "kelly", cap: int = 200000,
) -> dict:
    """Mo phong kiem dinh betting hai phia; chung nhan khi ca hai wealth
    tung cham 1/delta. bets='kelly' (oracle) hoac 'mixture' (luoi deu
    tren R', C' nhu bai bao: trung binh wealth Kelly theo luoi)."""
    L = math.log(1.0 / delta)
    if bets == "kelly":
        lam, mu = kelly_bets(R, C, alpha, gamma)
        lam_grid = [lam]
        mu_grid = [mu]
    elif bets == "mixture":
        lam_grid = [kelly_bets(r, C, alpha, gamma)[0] for r in
                    [alpha * (i + 0.5) / 40 for i in range(40)]]
        mu_grid = [kelly_bets(R, c, alpha, gamma)[1] for c in
                   [gamma + (1 - gamma) * (i + 0.5) / 40 for i in range(40)]]
    else:
        raise ValueError(bets)
    times = []
    by_deadline = 0
    for _ in range(runs):
        log_wr = [0.0] * len(lam_grid)
        log_wc = [0.0] * len(mu_grid)
        hit_r = hit_c = False
        t = 0
        while t < cap:
            t += 1
            d = 1 if rng.random() < C else 0
            w = 1 if (d and rng.random() < R) else 0
            xr = alpha * d - w
            xc = d - gamma
            for i, lam in enumerate(lam_grid):
                log_wr[i] += math.log1p(lam * xr)
            for i, mu in enumerate(mu_grid):
                log_wc[i] += math.log1p(mu * xc)
            if not hit_r:
                mx = max(log_wr)
                # log trung binh wealth = logsumexp - log K
                lse = mx + math.log(sum(math.exp(v - mx) for v in log_wr)) - math.log(len(log_wr))
                hit_r = lse >= L
            if not hit_c:
                mx = max(log_wc)
                lse = mx + math.log(sum(math.exp(v - mx) for v in log_wc)) - math.log(len(log_wc))
                hit_c = lse >= L
            if hit_r and hit_c:
                break
        times.append(t)
        if deadline is not None and t <= deadline:
            by_deadline += 1
    times.sort()
    return {
        "mean": sum(times) / len(times),
        "median": times[len(times) // 2],
        "q90": times[int(0.9 * len(times))],
        "p_deadline": (by_deadline / runs) if deadline is not None else None,
    }


def simulate_peeking(
    R: float, C: float, alpha: float, gamma: float, delta: float,
    n_max: int, runs: int, rng: random.Random,
) -> float:
    """Ti le chung nhan khi kiem tra p-value chinh xac sau MOI ca
    (khong hop le): tra ti le tung chung nhan truoc n_max."""
    # nguong cho tung n tinh truoc
    thr = {n: exact_thresholds(n, alpha, gamma, delta) for n in range(20, n_max + 1)}
    hits = 0
    for _ in range(runs):
        m = e = 0
        hit = False
        for n in range(1, n_max + 1):
            if rng.random() < C:
                m += 1
                if rng.random() < R:
                    e += 1
            if n >= 20:
                m_min, e_max = thr[n]
                if m >= m_min and e <= e_max[m]:
                    hit = True
                    break
        hits += hit
    return hits / runs


# ------------------------------------------------- thong tin theo ban ghi
def kl_infimum(probs: list[float], scores: list[float]) -> float:
    """inf KL(p||q) voi E_q[score] >= 0, khi E_p[score] < 0 (an toan).

    Nghiem q_i ti le p_i exp(theta s_i), theta >= 0 giai E_q[s] = 0.
    Tra 0 neu E_p[s] >= 0 (da vi pham / bien), inf neu khong the vi pham.
    """
    mean_p = sum(p * s for p, s in zip(probs, scores))
    if mean_p >= 0.0:
        return 0.0
    if max(scores) <= 0.0:
        return math.inf

    def mean_q(theta: float) -> float:
        ws = [p * math.exp(theta * s) for p, s in zip(probs, scores)]
        z = sum(ws)
        return sum(w * s for w, s in zip(ws, scores)) / z

    lo, hi = 0.0, 1.0
    while mean_q(hi) < 0.0:
        hi *= 2.0
        if hi > 1e7:
            return math.inf
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mean_q(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    theta = 0.5 * (lo + hi)
    ws = [p * math.exp(theta * s) for p, s in zip(probs, scores)]
    z = sum(ws)
    return sum(p * math.log(p / (w / z)) for p, w in zip(probs, ws) if p > 0.0)


@dataclass
class Mixture:
    """Hon hop K luat: profiles = list (prob, [(D_k, W_k), ...]), weights."""

    profiles: list  # [(prob, tuple[(d,w),...])]
    weights: list

    def aggregate(self) -> tuple[float, float]:
        """(R, C) cua hon hop."""
        C = 0.0
        CR = 0.0
        for prob, outs in self.profiles:
            dbar = sum(w * d for w, (d, _) in zip(self.weights, outs))
            wbar = sum(w * ww for w, (_, ww) in zip(self.weights, outs))
            C += prob * dbar
            CR += prob * wbar
        return (CR / C if C > 0 else 0.0), C

    def outcome_law(self):
        """Luat (D,W) cua luat duoc rut: [(prob, d, w)]."""
        agg: dict[tuple[int, int], float] = {}
        for prob, outs in self.profiles:
            for wk, (d, w) in zip(self.weights, outs):
                agg[(d, w)] = agg.get((d, w), 0.0) + prob * wk
        return [(p, d, w) for (d, w), p in sorted(agg.items())]

    def id_law(self):
        """Luat (k, D, W) da gop o trung: [(prob, k, d, w)]."""
        agg: dict[tuple[int, int, int], float] = {}
        for prob, outs in self.profiles:
            for k, (wk, (d, w)) in enumerate(zip(self.weights, outs)):
                agg[(k, d, w)] = agg.get((k, d, w), 0.0) + prob * wk
        return [(p, k, d, w) for (k, d, w), p in sorted(agg.items())]

    def episode_law(self):
        """Luat (Dbar, Wbar) cua episode day du: [(prob, dbar, wbar)]."""
        agg: dict[tuple[float, float], float] = {}
        for prob, outs in self.profiles:
            dbar = sum(w * d for w, (d, _) in zip(self.weights, outs))
            wbar = sum(w * ww for w, (_, ww) in zip(self.weights, outs))
            key = (round(dbar, 12), round(wbar, 12))
            agg[key] = agg.get(key, 0.0) + prob
        return [(p, d, w) for (d, w), p in sorted(agg.items())]

    def rates(self, alpha: float, gamma: float) -> dict:
        """Toc do thong tin theo ban ghi: outcome / ID / episode, hai phia."""
        R, C = self.aggregate()
        i_r, i_c, _ = info_rates(R, C, alpha, gamma)
        idl = self.id_law()
        id_r = kl_infimum([p for p, *_ in idl], [w - alpha * d for _, _, d, w in idl])
        id_c = kl_infimum([p for p, *_ in idl], [gamma - d for _, _, d, w in idl])
        epl = self.episode_law()
        ep_r = kl_infimum([p for p, *_ in epl], [w - alpha * d for _, d, w in epl])
        ep_c = kl_infimum([p for p, *_ in epl], [gamma - d for _, d, w in epl])
        return {
            "R": R, "C": C,
            "outcome": (i_r, i_c, min(i_r, i_c)),
            "id": (id_r, id_c, min(id_r, id_c)),
            "episode": (ep_r, ep_c, min(ep_r, ep_c)),
        }

    def variance_share(self, alpha: float, gamma: float) -> tuple[float, float]:
        """s_R, s_C: ti le phuong sai do rut luat (Proposition 6.3)."""
        def share(score_fn):
            # X = score cua luat duoc rut; Xbar = E[X|Z]
            ex = ex2 = exbar2 = 0.0
            for prob, outs in self.profiles:
                xs = [score_fn(d, w) for d, w in outs]
                xbar = sum(wk * x for wk, x in zip(self.weights, xs))
                ex += prob * xbar
                ex2 += prob * sum(wk * x * x for wk, x in zip(self.weights, xs))
                exbar2 += prob * xbar * xbar
            var_x = ex2 - ex * ex
            var_xbar = exbar2 - ex * ex
            if var_x <= 0:
                return 0.0
            return (var_x - var_xbar) / var_x

        s_r = share(lambda d, w: alpha * d - w)
        s_c = share(lambda d, w: d - gamma)
        return s_r, s_c


def two_rule_example(p_pp: float, p_m0: float, p_p0: float) -> Mixture:
    """Vi du co kiem soat muc 6: A luon tra loi, B chi tra loi khi ca hai
    dung. Profile: (++,) (+ A dung B dung), (-,0), (+,0). Trong so 1/2."""
    return Mixture(
        profiles=[
            (p_pp, ((1, 0), (1, 0))),
            (p_m0, ((1, 1), (0, 0))),
            (p_p0, ((1, 0), (0, 0))),
        ],
        weights=[0.5, 0.5],
    )


def trinomial_power(n: int, probs: tuple[float, float, float], accept) -> float:
    """Xac suat chap nhan chinh xac tren dem 3 loai (i, j, n-i-j)."""
    p1, p2, p3 = probs
    total = 0.0
    for i in range(n + 1):
        for j in range(n + 1 - i):
            k = n - i - j
            if accept(i, j, k):
                total += math.exp(
                    math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(j + 1)
                    - math.lgamma(k + 1)
                    + (i * math.log(p1) if i else 0.0)
                    + (j * math.log(p2) if j else 0.0)
                    + (k * math.log(p3) if k else 0.0)
                )
    return total


def np_bound(n: int, p_law: list[float], q_law: list[float], delta: float) -> float:
    """Can Neyman-Pearson: luc toi da cua kiem dinh muc delta duoi q
    (luat bien khong an toan) khi luat that la p, tren dem da thuc.

    Liet ke moi vector dem, sap theo ti le hop ly, chap nhan tham lam
    voi ngau nhien hoa o nguong.
    """
    pairs = [(pp, qq) for pp, qq in zip(p_law, q_law) if pp > 0.0 or qq > 0.0]
    p_law = [pp for pp, _ in pairs]
    q_law = [qq for _, qq in pairs]
    k = len(p_law)
    lg = [math.lgamma(i + 1) for i in range(n + 1)]
    logp_cell = [math.log(pp) if pp > 0 else -math.inf for pp in p_law]
    logq_cell = [math.log(qq) if qq > 0 else -math.inf for qq in q_law]
    cells = []  # (lr, p_prob, q_prob)

    def rec(idx: int, remaining: int, counts: list[int]):
        if idx == k - 1:
            counts.append(remaining)
            logp = lg[n]
            logq = lg[n]
            for c, lp, lq in zip(counts, logp_cell, logq_cell):
                logp -= lg[c]
                logq -= lg[c]
                if c:
                    logp += c * lp
                    logq += c * lq
            p_prob = math.exp(logp) if logp > -math.inf else 0.0
            q_prob = math.exp(logq) if logq > -math.inf else 0.0
            lr = (p_prob / q_prob) if q_prob > 0 else math.inf
            cells.append((lr, p_prob, q_prob))
            counts.pop()
            return
        for c in range(remaining + 1):
            counts.append(c)
            rec(idx + 1, remaining - c, counts)
            counts.pop()

    rec(0, n, [])
    cells.sort(key=lambda t: -t[0])
    power = 0.0
    size = 0.0
    for lr, pp, qq in cells:
        if size + qq <= delta:
            size += qq
            power += pp
        else:
            frac = (delta - size) / qq if qq > 0 else 0.0
            power += frac * pp
            break
    return power


def tilted_law(probs: list[float], scores: list[float]) -> list[float]:
    """Luat bien q ti le p exp(theta s) voi E_q[s] = 0 (theta >= 0)."""
    mean_p = sum(p * s for p, s in zip(probs, scores))
    if mean_p >= 0.0:
        return list(probs)

    def mean_q(theta: float) -> float:
        ws = [p * math.exp(theta * s) for p, s in zip(probs, scores)]
        return sum(w * s for w, s in zip(ws, scores)) / sum(ws)

    lo, hi = 0.0, 1.0
    while mean_q(hi) < 0.0:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mean_q(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    theta = 0.5 * (lo + hi)
    ws = [p * math.exp(theta * s) for p, s in zip(probs, scores)]
    z = sum(ws)
    return [w / z for w in ws]


# ------------------------------------------------------------- chon chinh sach
def dev_estimates(R: float, C: float, S: int, rng: random.Random) -> tuple[float, float]:
    """Uoc luong (Rhat, Chat) tu S ca phat trien."""
    m = rng.binomialvariate(S, C)
    if m == 0:
        return 1.0, 0.0
    e = rng.binomialvariate(m, R)
    return e / m, m / S


def info_estimate(Rhat: float, Chat: float, alpha: float, gamma: float) -> float:
    """Ihat_min theo muc 4: 0 neu uoc luong da vi pham."""
    i_r = Chat * kl(Rhat, alpha) if (Chat > 0 and Rhat < alpha) else 0.0
    i_c = kl(Chat, gamma) if Chat > gamma else 0.0
    return min(i_r, i_c)


def select_policy(candidates, estimates, rule: str, alpha: float, gamma: float,
                  n: int, delta: float, kappa: float = 1.0,
                  margins: tuple[float, float] = (0.05, 0.05)):
    """Chon ung vien re nhat thoa quy tac; None neu khong ai dat (khong
    bat dau hieu chuan). candidates: list[Policy], estimates: list[(Rhat,Chat)]."""
    best = None
    for pol, (rh, ch) in zip(candidates, estimates):
        if rule == "info":
            ok = info_estimate(rh, ch, alpha, gamma) >= kappa * math.log(1.0 / delta) / n
        elif rule == "margin":
            ok = rh <= alpha - margins[0] and ch >= gamma + margins[1]
        elif rule == "cheapest-safe-est":
            ok = rh <= alpha and ch >= gamma
        else:
            raise ValueError(rule)
        if ok and (best is None or pol.cost < best.cost):
            best = pol
    return best


def random_mixture(rng: random.Random, K: int = 2) -> Mixture:
    """Hon hop ngau nhien: moi luat k co (C_k, R_k) rieng, profile chung
    qua mot bien tiem an: ca 'de'/'kho' lam tuong quan cac luat."""
    weights = [1.0 / K] * K
    # hai trang thai tiem an
    profiles_map: dict[tuple, float] = {}
    for state, ps in ((0, 0.6), (1, 0.4)):
        cks = [rng.uniform(0.55, 0.98) if state == 0 else rng.uniform(0.3, 0.8)
               for _ in range(K)]
        rks = [rng.uniform(0.02, 0.2) if state == 0 else rng.uniform(0.15, 0.45)
               for _ in range(K)]
        # liet ke profile
        def rec(k: int, prob: float, outs: list):
            if k == K:
                key = tuple(outs)
                profiles_map[key] = profiles_map.get(key, 0.0) + ps * prob
                return
            rec(k + 1, prob * (1 - cks[k]), outs + [(0, 0)])
            rec(k + 1, prob * cks[k] * (1 - rks[k]), outs + [(1, 0)])
            rec(k + 1, prob * cks[k] * rks[k], outs + [(1, 1)])
        rec(0, 1.0, [])
    profiles = [(p, outs) for outs, p in profiles_map.items() if p > 1e-12]
    return Mixture(profiles=profiles, weights=weights)


# ------------------------------------------- luat nhat quan cau truc Sigma
def _nelder_mead(f, x0, step=0.5, iters=4000):
    n = len(x0)
    pts = [list(x0)]
    for i in range(n):
        p = list(x0)
        p[i] += step
        pts.append(p)
    vals = [f(p) for p in pts]
    for _ in range(iters):
        order = sorted(range(n + 1), key=lambda i: vals[i])
        pts = [pts[i] for i in order]
        vals = [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) < 1e-12:
            break
        centroid = [sum(pts[i][j] for i in range(n)) / n for j in range(n)]
        xr = [centroid[j] + (centroid[j] - pts[-1][j]) for j in range(n)]
        fr = f(xr)
        if fr < vals[0]:
            xe = [centroid[j] + 2.0 * (centroid[j] - pts[-1][j]) for j in range(n)]
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = [centroid[j] + 0.5 * (pts[-1][j] - centroid[j]) for j in range(n)]
            fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    pts[i] = [pts[0][j] + 0.5 * (pts[i][j] - pts[0][j]) for j in range(n)]
                    vals[i] = f(pts[i])
    best = min(range(n + 1), key=lambda i: vals[i])
    return pts[best], vals[best]


def _record_cells(mix: Mixture, record: str):
    """Danh sach o ban ghi va ma tran profile -> phan phoi tren o."""
    cells: dict = {}
    rows = []
    for prob, outs in mix.profiles:
        dist: dict = {}
        if record == "outcome":
            for wk, (d, w) in zip(mix.weights, outs):
                dist[(d, w)] = dist.get((d, w), 0.0) + wk
        elif record == "id":
            for k, (wk, (d, w)) in enumerate(zip(mix.weights, outs)):
                dist[(k, d, w)] = dist.get((k, d, w), 0.0) + wk
        elif record == "episode":
            dbar = sum(wk * d for wk, (d, _) in zip(mix.weights, outs))
            wbar = sum(wk * w for wk, (_, w) in zip(mix.weights, outs))
            dist[(round(dbar, 12), round(wbar, 12))] = 1.0
        else:
            raise ValueError(record)
        rows.append(dist)
        for c in dist:
            cells.setdefault(c, len(cells))
    cell_list = sorted(cells, key=lambda c: cells[c])
    matrix = [[row.get(c, 0.0) for c in cell_list] for row in rows]
    return cell_list, matrix


def sigma_rate_and_law(mix: Mixture, alpha: float, gamma: float,
                       record: str, side: str):
    """inf KL(p_record || q_record) tren q nhat quan Sigma vi pham phia
    `side` ('risk'/'cov'), kem luat bien q_record dat infimum.

    Day la I*_j / I^ID_j / Ibar_j cua Proposition 6.2 khi mo hinh biet
    tap profile kha thi Sigma. Toi uu tren simplex profile bang
    Nelder-Mead tren logits + phat mem rang buoc.
    """
    cells, matrix = _record_cells(mix, record)
    p_prof = [p for p, _ in mix.profiles]
    p_rec = [sum(p_prof[i] * matrix[i][j] for i in range(len(p_prof)))
             for j in range(len(cells))]

    def cell_score(c):
        d, w = c[-2], c[-1]
        return (w - alpha * d) if side == "risk" else (gamma - d)

    prof_score = []
    for outs in [o for _, o in mix.profiles]:
        dbar = sum(wk * d for wk, (d, _) in zip(mix.weights, outs))
        wbar = sum(wk * w for wk, (_, w) in zip(mix.weights, outs))
        prof_score.append((wbar - alpha * dbar) if side == "risk" else (gamma - dbar))
    if sum(p * s for p, s in zip(p_prof, prof_score)) >= 0.0:
        return 0.0, p_rec

    def objective(logits):
        mx = max(logits)
        ex = [math.exp(v - mx) for v in logits]
        z = sum(ex)
        q_prof = [v / z for v in ex]
        q_rec = [sum(q_prof[i] * matrix[i][j] for i in range(len(q_prof)))
                 for j in range(len(cells))]
        kl_val = sum(p * math.log(p / q) for p, q in zip(p_rec, q_rec)
                     if p > 0.0 and q > 0.0)
        if any(p > 0.0 and q <= 0.0 for p, q in zip(p_rec, q_rec)):
            return 1e6
        mean_s = sum(q * s for q, s in zip(q_prof, prof_score))
        penalty = 1e4 * min(0.0, mean_s) ** 2 + 100.0 * max(0.0, -mean_s)
        return kl_val + penalty

    x0 = [math.log(max(p, 1e-9)) for p in p_prof]
    logits, _ = _nelder_mead(objective, x0, step=0.7, iters=3000)
    mx = max(logits)
    ex = [math.exp(v - mx) for v in logits]
    z = sum(ex)
    q_prof = [v / z for v in ex]
    q_rec = [sum(q_prof[i] * matrix[i][j] for i in range(len(q_prof)))
             for j in range(len(cells))]
    rate = sum(p * math.log(p / q) for p, q in zip(p_rec, q_rec) if p > 0.0)
    return rate, q_rec
