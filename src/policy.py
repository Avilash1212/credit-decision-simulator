"""Turn predicted risk into a lending policy: approvals, defaults and profit at each cut-off."""
import numpy as np, pandas as pd
GAIN, LOSS = 4000, 32000          # ₹ per good customer / per default (₹50k, 12-month personal loan; ASSUMPTIONS)
MAX_BAD_RATE = 0.04               # guardrail: default rate among approved
CUTOFFS = np.round(np.arange(0.02, 0.41, 0.01), 2)

def policy_table(p, y, cutoffs=CUTOFFS, gain=GAIN, loss=LOSS, bad_mult=1.0, flag=None):
    y = np.asarray(y); rows = []
    for c in cutoffs:
        ok = p <= c; n_ok = ok.sum(); bad = y[ok].sum() * bad_mult
        r = {"cutoff": c, "approval_rate": n_ok / len(y), "bad_rate_approved": bad / max(n_ok, 1),
             "good_rejected": ((~ok) & (y == 0)).sum() / (y == 0).sum(),
             "profit_per_1000_lakh": 1000 * ((n_ok - bad) * gain - bad * loss) / len(y) / 1e5}
        if flag is not None: r["approval_income_missing"] = ok[flag == 1].mean()
        rows.append(r)
    return pd.DataFrame(rows)

def choose(tab, max_bad=MAX_BAD_RATE):
    ok = tab[tab.bad_rate_approved <= max_bad]
    return ok.loc[ok.profit_per_1000_lakh.idxmax()]
