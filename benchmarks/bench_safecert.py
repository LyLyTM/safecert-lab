"""Benchmark safecert-lab: 15 bang doi chieu Wu & Rus (arXiv:2612.26192).

Chay: python3 benchmarks/bench_safecert.py
"""
import math
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from safecert_lab import core as sc

A, G, D = 0.25, 0.70, 0.05
L = math.log(1 / D)


def table(title):
    print(f"\n=== {title} ===")


def main():
    t0 = time.time()
    rng = random.Random(20261220)

    # 1. Tai lap DET (bai bao Bang 1/2/3/7: R=0,183 C=0,799 lam tron)
    table("1. DET: thong tin, luc 367, n90 (bai bao: L/I=297, luc 0,85/0,61, n90 431/658/986)")
    R, C = 0.183, 0.799
    i_r, i_c, i_min = sc.info_rates(R, C, A, G)
    print(f"I_R={i_r:.5f} I_C={i_c:.5f} L/I={L/i_min:.0f} "
          f"L/kl(lbar)={L/sc.hb_rate(R,C,A):.0f} L/hoeff={L/sc.hoeffding_rate(R,C,A):.0f}")
    print(f"luc367 exact={sc.exact_power(367,R,C,A,G,D):.3f} "
          f"HB={sc.hb_power(367,R,C,A,G,D):.3f} Hoeff={sc.hoeffding_power(367,R,C,A,G,D):.3f}")
    for name, fn, lo in (("exact", sc.exact_power, 380), ("HB", sc.hb_power, 550),
                         ("Hoeff", sc.hoeffding_power, 850)):
        n90 = sc.n_for_power(lambda n, f=fn: f(n, R, C, A, G, D), 0.9, lo=lo)
        print(f"n90 {name}={n90}  n90*I/L={n90*i_min/L:.2f}")

    # 2. Bay chinh sach an toan re nhat: bien -> 0 thi luc -> <= delta
    table("2. Bay bien nho (C=0,85, n=367): luc theo bien rui ro alpha-R")
    for margin in (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10):
        r = A - margin
        print(f"bien={margin:.3f} I_R={sc.info_rates(r,0.85,A,G)[0]:.5f} "
              f"luc367={sc.exact_power(367,r,0.85,A,G,D):.3f} "
              f"L/I={sc.first_order_mean(r,0.85,A,G,D):.0f}")

    # 3. Bien can thiet theo n (Corollary 4.1) + kiem chung luc that
    table("3. Bien can thiet kappa=1 (I0=L/n) va luc exact tai bien do")
    for n in (150, 367, 734, 1468, 5000):
        m_r, m_c = sc.required_margins(L / n, 0.80, A, G)
        p = sc.exact_power(n, A - m_r, G + m_c, A, G, D)
        print(f"n={n} bien_R~{m_r:.3f} bien_C~{m_c:.3f} luc tai bien={p:.3f}")

    # 4. Hieu luc tai bien (validity) + roi rac
    table("4. Luc tai bien khong an toan (phai <= delta=0,05), n=367")
    for label, r, c in [("R=alpha,C=0,80", A, 0.80), ("R=alpha,C=0,99", A, 0.99),
                        ("R=0,10,C=gamma", 0.10, G), ("R=0,24,C=gamma", 0.24, G),
                        ("R=alpha,C=gamma", A, G), ("R=0,30,C=0,90", 0.30, 0.90)]:
        print(f"{label}: exact={sc.exact_power(367,r,c,A,G,D):.4f} "
              f"HB={sc.hb_power(367,r,c,A,G,D):.4f} Hoeff={sc.hoeffding_power(367,r,c,A,G,D):.4f}")

    # 5. Phat HB theo ti le hoan (Proposition 5.1)
    table("5. Ti so toc do HB/exact phia rui ro theo C (R=0,15); Hoeffding/exact")
    for c in (0.30, 0.50, 0.70, 0.80, 0.90, 0.99):
        ir = c * sc.kl(0.15, A)
        print(f"C={c:.2f} HB/I_R={sc.hb_rate(0.15,c,A)/ir:.3f} "
              f"Hoeff/I_R={sc.hoeffding_rate(0.15,c,A)/ir:.3f} "
              f"n90 phat HB~{ir/sc.hb_rate(0.15,c,A):.2f}x")

    # 6. n90*I/L tren chinh sach tong hop + ti so HB/exact (bai bao 1,41-1,71; trung vi 1,43)
    table("6. 24 chinh sach tong hop: n90*I/L va ti so n90 HB/exact")
    ratios, hb_ratios = [], []
    for i in range(24):
        r = rng.uniform(0.05, 0.21)
        c = rng.uniform(0.75, 0.95)
        i_min = sc.info_rates(r, c, A, G)[2]
        lo = max(30, int(0.9 * L / i_min))
        n90 = sc.n_for_power(lambda n, r=r, c=c: sc.exact_power(n, r, c, A, G, D), 0.9, lo=lo)
        n90hb = sc.n_for_power(lambda n, r=r, c=c: sc.hb_power(n, r, c, A, G, D), 0.9, lo=lo)
        ratios.append(n90 * i_min / L)
        hb_ratios.append(n90hb / n90)
    print(f"n90*I/L: min={min(ratios):.2f} trung vi={statistics.median(ratios):.2f} "
          f"max={max(ratios):.2f} (can duoi ly thuyet kl(0,9||delta)/L={sc.kl(0.9,D)/L:.2f})")
    print(f"n90 HB/exact: min={min(hb_ratios):.2f} trung vi={statistics.median(hb_ratios):.2f} "
          f"max={max(hb_ratios):.2f}")

    # 7. Betting: Kelly oracle vs mixture vs L/I; han chot vs mot lan
    table("7. Betting DET (MC): trung binh, P(chung nhan <=734); exact mot lan 734")
    kelly = sc.simulate_betting(R, C, A, G, D, runs=800, rng=rng, deadline=734)
    print(f"Kelly oracle: mean={kelly['mean']:.0f} q90={kelly['q90']} P734={kelly['p_deadline']:.3f} "
          f"(L/I={sc.first_order_mean(R,C,A,G,D):.0f}, bai bao oracle mean 318)")
    print(f"exact mot lan n=734: luc={sc.exact_power(734,R,C,A,G,D):.3f} "
          f"(bai bao planned 2 looks 0,975; anytime 0,874)")
    # chinh sach can bang I_R=I_C: overhead sqrt(L)
    r_bal = 0.15
    target = sc.info_rates(r_bal, 0.85, A, G)[0]
    lo_c, hi_c = G + 1e-6, 0.99
    for _ in range(60):
        mid = 0.5 * (lo_c + hi_c)
        if sc.kl(mid, G) < target:
            lo_c = mid
        else:
            hi_c = mid
    c_bal = 0.5 * (lo_c + hi_c)
    bal = sc.simulate_betting(r_bal, c_bal, A, G, D, runs=800, rng=rng)
    print(f"can bang I_R=I_C (R={r_bal},C={c_bal:.3f}): mean={bal['mean']:.0f} "
          f"L/I={sc.first_order_mean(r_bal,c_bal,A,G,D):.0f} ti so={bal['mean']/sc.first_order_mean(r_bal,c_bal,A,G,D):.2f}")

    # 8. Nhin lien tuc + nhieu chinh sach
    table("8. Nhin p-value sau moi ca (bien R=alpha) va chung nhan bat ky trong K chinh sach")
    peek = sc.simulate_peeking(A, 0.95, A, G, D, n_max=500, runs=600, rng=rng)
    print(f"peeking toi 500 ca: ti le chung nhan sai={peek:.3f} (delta={D})")
    for K in (1, 5, 10, 20):
        p_any = 1 - (1 - sc.exact_power(367, A, 0.95, A, G, D)) ** K
        p_bonf = 1 - (1 - sc.exact_power(367, A, 0.95, A, G, D / K)) ** K
        print(f"K={K}: P(it nhat 1 sai)={p_any:.3f}  Bonferroni delta/K: {p_bonf:.3f}")

    # 9. Chon chinh sach bang du lieu phat trien S
    table("9. Chon chinh sach (n=367): info kappa=1 vs margin (0,05;0,05) vs re-nhat-an-toan-uoc-luong")
    cands = []
    for i in range(21):
        r = 0.24 - 0.008 * i          # 0,24 -> 0,08
        c = 0.72 + 0.011 * i          # 0,72 -> 0,94
        cost = 1.0 + 0.35 * i
        cands.append(sc.Policy(R=r, C=c, cost=cost, name=f"p{i}"))
    powers = {id(p): sc.exact_power(367, p.R, p.C, A, G, D) for p in cands}
    for s_ratio in (0.25, 0.5, 1.0, 2.0, 4.0):
        S = int(367 * s_ratio)
        line = f"S/n={s_ratio}: "
        for rule in ("info", "margin", "cheapest-safe-est"):
            cert = cost_sum = started = 0.0
            trials = 300
            for _ in range(trials):
                est = [sc.dev_estimates(p.R, p.C, S, rng) for p in cands]
                chosen = sc.select_policy(cands, est, rule, A, G, 367, D)
                if chosen is not None:
                    started += 1
                    cert += powers[id(chosen)]
                    cost_sum += chosen.cost
            line += (f"{rule}: batdau={started/trials:.2f} chungnhan={cert/trials:.3f} "
                     f"cost={cost_sum/max(started,1):.2f} | ")
        print(line)

    # 10. Co mau phat trien de phan biet I<=b va I>=2b (Remark 4.2)
    table("10. P(bat dau | I_min=2b) theo S/n, quy tac sqrt(Ihat)>=sqrt(b)+z_0,2/sqrt(2S)")
    n = 367
    b = L / n
    # chinh sach co I_R=I_C=2b: giai R, C
    def solve_R(Cfix, target):
        lo_r, hi_r = 0.001, A - 1e-9
        for _ in range(80):
            mid = 0.5 * (lo_r + hi_r)
            if Cfix * sc.kl(mid, A) > target:
                lo_r = mid
            else:
                hi_r = mid
        return 0.5 * (lo_r + hi_r)

    def solve_C(target):
        lo_c, hi_c = G + 1e-9, 0.999
        for _ in range(80):
            mid = 0.5 * (lo_c + hi_c)
            if sc.kl(mid, G) < target:
                lo_c = mid
            else:
                hi_c = mid
        return 0.5 * (lo_c + hi_c)

    c2 = solve_C(2 * b)
    r2 = solve_R(c2, 2 * b)
    z = 0.8416212336  # Phi^-1(0,8)
    for s_ratio in (0.5, 1.0, 1.62, 2.76, 4.26, 8.0):
        S = int(n * s_ratio)
        thr = math.sqrt(b) + z / math.sqrt(2 * S)
        start = 0
        trials = 800
        for _ in range(trials):
            rh, ch = sc.dev_estimates(r2, c2, S, rng)
            i_rh = ch * sc.kl(rh, A) if rh < A else 0.0
            i_ch = sc.kl(ch, G) if ch > G else 0.0
            if math.sqrt(i_rh) >= thr and math.sqrt(i_ch) >= thr:
                start += 1
        print(f"S/n={s_ratio}: P(bat dau ca hai phia)={start/trials:.3f} "
              f"(bai bao: S~2,76n cho 80% mot phia, ~4,26n cho 80% ca hai)")

    # 11. Vi du co kiem soat muc 6 / Bang 14
    table("11. Vi du hai luat n=150: rate theo ban ghi + NP bound (bai bao Bang 14)")
    for label, mix in (("risk-limiting", sc.two_rule_example(0.70, 0.255, 0.045)),
                       ("cov-limiting", sc.two_rule_example(0.53, 0.10, 0.37))):
        r_mix, c_mix = mix.aggregate()
        print(f"{label}: R={r_mix:.3f} C={c_mix:.3f} exact={sc.exact_power(150,r_mix,c_mix,A,G,D):.3f}")
        for record in ("outcome", "id", "episode"):
            cells, matrix = sc._record_cells(mix, record)
            pp = [p for p, _ in mix.profiles]
            p_rec = [sum(pp[i] * matrix[i][j] for i in range(len(pp))) for j in range(len(cells))]
            bounds, rates = [], []
            for side in ("risk", "cov"):
                rate, q = sc.sigma_rate_and_law(mix, A, G, record, side)
                rates.append(rate)
                bounds.append(sc.np_bound(150, p_rec, q, D))
            print(f"  {record}: I_R={rates[0]:.5f} I_C={rates[1]:.5f} "
                  f"NP bound={min(bounds):.3f}")
    p_complete = sc.trinomial_power(150, (0.70, 0.255, 0.045),
                                    lambda i, j, k: 2 * i - 3 * j + k >= 51 and i >= 71)
    print(f"complete-episode test bai bao (risk): luc={p_complete:.3f} (bai bao 0,972)")

    # 12. Ti le phuong sai s va he so tang 1/(1-s) (Proposition 6.3)
    table("12. Hai luat gan bien: Ibar_R/I_R thuc vs 1/(1-s_R) vs 2/(1+rho)")
    for rho in (-0.25, 0.0, 0.5, 0.9):
        # profile chung: X_k = alpha D_k - W_k mo hinh hoa bang diem lien tuc
        # dung profile roi rac: moi luat dung/sai/de voi tuong quan rho
        # Xay dung: bien tiem an chung u; luat k sai khi u vuot nguong
        # Don gian: profile 4 trang thai (sai_k) voi xac suat tu rho, C=1
        p_err = 0.23  # gan alpha=0,25
        p11 = p_err * p_err + rho * p_err * (1 - p_err)
        p10 = p_err - p11
        p00 = 1 - 2 * p_err + p11
        if min(p11, p10, p00) < 0:
            continue
        mix = sc.Mixture(
            profiles=[(p11, ((1, 1), (1, 1))), (p10, ((1, 1), (1, 0))),
                      (p10, ((1, 0), (1, 1))), (p00, ((1, 0), (1, 0)))],
            weights=[0.5, 0.5])
        rates = mix.rates(A, G)
        s_r, _ = mix.variance_share(A, G)
        print(f"rho={rho:+.1f} s_R={s_r:.3f} Ibar/I={rates['episode'][0]/rates['outcome'][0]:.3f} "
              f"1/(1-s)={1/(1-s_r):.3f} 2/(1+rho)={2/(1+rho):.3f}")

    # 13. Hon hop ngau nhien: phan phoi he so tang episode
    table("13. 200 hon hop ngau nhien K=2: he so tang Ibar_min/I_min va ID")
    gains, id_gains, bottleneck_block = [], [], 0
    total = 0
    for _ in range(200):
        mix = sc.random_mixture(rng, K=2)
        r_mix, c_mix = mix.aggregate()
        if not (0 < r_mix < A and G < c_mix < 1):
            continue
        total += 1
        rates = mix.rates(A, G)
        gains.append(rates["episode"][2] / rates["outcome"][2])
        id_gains.append(rates["id"][2] / rates["outcome"][2])
        # phia khong gioi han tang nhung phia gioi han khong: gain ~1
        if gains[-1] < 1.01:
            bottleneck_block += 1
    gains.sort(); id_gains.sort()
    print(f"n={total} gain episode: trung vi={statistics.median(gains):.3f} "
          f"p90={gains[int(0.9*len(gains))]:.3f} max={gains[-1]:.3f}")
    print(f"gain ID: trung vi={statistics.median(id_gains):.4f} max={id_gains[-1]:.3f}; "
          f"gain<1,01 o {bottleneck_block}/{total} hon hop (nut co chai khong doi)")

    # 14. Episode betting vs exact tai han chot theo he so tang thong tin
    table("14. Ho hai luat: exact mot lan vs NP bound episode tai n80 cua exact")
    for p_m0 in (0.30, 0.255, 0.20, 0.15, 0.10):
        p_pp = 0.70
        p_p0 = 1 - p_pp - p_m0
        if p_p0 < 0:
            continue
        mix = sc.two_rule_example(p_pp, p_m0, p_p0)
        r_mix, c_mix = mix.aggregate()
        if not (r_mix < A and c_mix > G):
            continue
        rates = mix.rates(A, G)
        gain = rates["episode"][2] / rates["outcome"][2]
        n80 = sc.n_for_power(lambda n, r=r_mix, c=c_mix: sc.exact_power(n, r, c, A, G, D),
                             0.8, lo=40)
        cells, matrix = sc._record_cells(mix, "episode")
        pp = [p for p, _ in mix.profiles]
        p_rec = [sum(pp[i] * matrix[i][j] for i in range(len(pp))) for j in range(len(cells))]
        bounds = []
        for side in ("risk", "cov"):
            _, q = sc.sigma_rate_and_law(mix, A, G, "episode", side)
            bounds.append(sc.np_bound(n80, p_rec, q, D))
        print(f"p(-,0)={p_m0:.3f} R={r_mix:.3f} C={c_mix:.3f} gain={gain:.2f} "
              f"n80={n80} NP bound episode={min(bounds):.3f} (exact=0,80)")

    # 15. Mat tien chi phi chung nhan duoc + hoa von ghi episode
    table("15. Chi phi re nhat an toan vs chung nhan duoc (kappa=1) theo n; hoa von ghi")
    frontier = []
    for i in range(41):
        r = 0.245 - 0.004 * i
        c = 0.715 + 0.006 * i
        frontier.append(sc.Policy(R=r, C=c, cost=1.0 + 0.22 * i))
    cheapest_safe = min((p for p in frontier if p.safe(A, G)), key=lambda p: p.cost)
    print(f"re nhat an toan that: cost={cheapest_safe.cost:.2f} R={cheapest_safe.R:.3f} "
          f"C={cheapest_safe.C:.3f} luc367={sc.exact_power(367,cheapest_safe.R,cheapest_safe.C,A,G,D):.3f}")
    for n in (150, 367, 734, 1468, 5000):
        ok = [p for p in frontier
              if sc.info_rates(p.R, p.C, A, G)[2] >= L / n]
        if ok:
            best = min(ok, key=lambda p: p.cost)
            print(f"n={n}: re nhat dat I>=L/n cost={best.cost:.2f} "
                  f"(+{100*(best.cost/cheapest_safe.cost-1):.0f}%) luc={sc.exact_power(n,best.R,best.C,A,G,D):.3f}")
    print("hoa von ghi episode: chi dang khi Ibar/I > ti so chi phi ghi moi ca "
          "(bai bao muc 6); gain trung vi bang 13 cho nguong hoa von tuong ung")

    print(f"\nTong thoi gian: {time.time()-t0:.1f} giay")


if __name__ == "__main__":
    main()
