import sys, numpy as np; sys.path.insert(0, "src")
from policy import policy_table, choose

def test_more_cutoff_means_more_approvals():
    rng = np.random.default_rng(0); p = rng.random(5000); y = (rng.random(5000) < p * 0.2).astype(int)
    t = policy_table(p, y)
    assert t.approval_rate.is_monotonic_increasing
    assert ((t.approval_rate >= 0) & (t.approval_rate <= 1)).all()

def test_profit_arithmetic():
    t = policy_table(np.array([0.01, 0.01, 0.5]), np.array([0, 1, 1]), [0.1], gain=4000, loss=32000)
    # 2 approved: 1 good (+4000), 1 bad (-32000) over 3 applicants -> per 1000, in lakh
    assert abs(t.profit_per_1000_lakh[0] - 1000 * (4000 - 32000) / 3 / 1e5) < 1e-9

def test_costlier_defaults_never_loosen_policy():
    rng = np.random.default_rng(1); p = rng.random(20000) * 0.4; y = (rng.random(20000) < p).astype(int)
    a = choose(policy_table(p, y, loss=24000), 1.0).cutoff; b = choose(policy_table(p, y, loss=48000), 1.0).cutoff
    assert b <= a
