"""Credit Decision Simulator: a teaching tool. It does not make real credit decisions."""
import sys, pathlib, numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from model import load_clean, split, fit, reasons, NAMES
from policy import policy_table, CUTOFFS
from sklearn.metrics import roc_auc_score

st.set_page_config(page_title="Credit Decision Simulator", layout="wide")
st.title("Credit Decision Simulator")
st.caption("A PM portfolio project by Avilash Hazra · Personal loan, ₹50,000 over 12 months · Data: Give Me Some Credit (US borrowers, Kaggle). "
           "**This is a teaching simulator. It does not make real credit decisions.** Profit figures rest on stated assumptions.")

DATA = ROOT / "data/cs-training.csv"
@st.cache_resource
def build():
    if not DATA.exists():   # hosted version: Kaggle data isn't redistributed, so use saved validation scores
        a = np.load(ROOT / "artifacts/val_scores.npz")
        return None, None, None, a["y"], a["p"], a["income_missing"]
    X, y = load_clean(DATA); X_tr, X_va, X_te, y_tr, y_va, y_te = split(X, y)
    cols = [c for c in X.columns if c != "age"]
    m = fit(X_tr, y_tr, cols)
    return m, cols, X_va, y_va.values, m.predict_proba(X_va[cols])[:, 1], X_va.income_missing.values
model, COLS, X_va, y_va, p_va, inc_missing = build()

with st.sidebar:
    st.header("Assumptions")
    gain = st.number_input("Profit per good customer (₹)", 1000, 10000, 4000, 500)
    loss = st.number_input("Loss per default (₹)", 10000, 50000, 32000, 2000)
    bad_mult = st.slider("Bad year: defaults rise by", 0, 60, 0, 5, format="%d%%") / 100 + 1
    ceiling = st.slider("Guardrail: max default rate among approved", 0.02, 0.06, 0.04, 0.005, format="%.3f")
    st.caption("Model: logistic regression, age excluded. Validation AUC %.3f" % roc_auc_score(y_va, p_va))

tab = policy_table(p_va, y_va, CUTOFFS, gain, loss, bad_mult, inc_missing)
ok = tab[tab.bad_rate_approved <= ceiling]
best = ok.loc[ok.profit_per_1000_lakh.idxmax()] if len(ok) else None

t1, t2, t3, t4 = st.tabs(["1 · Cut-off policy", "2 · Applicant lookup", "3 · New-to-credit gap", "4 · Limits (illustration)"])

with t1:
    cut = st.slider("Approve if predicted default risk is at or below", 0.02, 0.40, 0.12, 0.01, format="%.2f")
    row = tab.loc[(tab.cutoff - cut).abs().idxmin()]
    c = st.columns(5)
    c[0].metric("Approved", f"{row.approval_rate:.1%}")
    c[1].metric("Default rate (approved)", f"{row.bad_rate_approved:.1%}",
                "within guardrail" if row.bad_rate_approved <= ceiling else "breaks guardrail",
                delta_color="normal" if row.bad_rate_approved <= ceiling else "inverse")
    c[2].metric("Good customers rejected", f"{row.good_rejected:.1%}")
    c[3].metric("Profit per 1,000 applicants", f"₹{row.profit_per_1000_lakh:.1f} lakh")
    c[4].metric("No-income applicants approved", f"{row.approval_income_missing:.1%}")
    def base(fig, title, ytitle):
        fig.add_vline(x=cut, line_dash="dash", annotation_text="your cut-off")
        if best is not None: fig.add_vline(x=best.cutoff, line_dash="dot", line_color="#27ae60", annotation_text="max profit", annotation_position="bottom right")
        fig.update_layout(height=330, title=title, xaxis_title="Cut-off (predicted default risk)", yaxis_title=ytitle, showlegend=False, margin=dict(t=50))
        return fig
    g1, g2, g3 = st.columns(3)
    f = go.Figure(go.Scatter(x=tab.cutoff, y=tab.profit_per_1000_lakh, line=dict(color="#27ae60", width=3)))
    g1.plotly_chart(base(f, "Profit per 1,000 applicants", "₹ lakh"), width="stretch")
    f = go.Figure(go.Scatter(x=tab.cutoff, y=tab.approval_rate * 100, line=dict(color="#2980b9", width=3)))
    g2.plotly_chart(base(f, "Approved", "% of applicants"), width="stretch")
    f = go.Figure(go.Scatter(x=tab.cutoff, y=tab.bad_rate_approved * 100, line=dict(color="#c0392b", width=3)))
    f.add_hline(y=ceiling * 100, line_color="#c0392b", line_dash="dot", annotation_text="guardrail")
    g3.plotly_chart(base(f, "Default rate among approved", "%"), width="stretch")
    if best is not None:
        st.info(f"Under these assumptions, profit peaks at a **{best.cutoff:.2f}** cut-off "
                f"({best.approval_rate:.1%} approved, {best.bad_rate_approved:.1%} defaults, ₹{best.profit_per_1000_lakh:.1f} lakh).")
    else:
        st.error("No cut-off meets the guardrail under these assumptions. Tighten policy or revisit the ceiling.")
    with st.expander("Full cut-off table"): st.dataframe(tab.round(3), hide_index=True, width="stretch")

with t2:
    st.subheader("Why was this applicant approved or declined?")
    if model is None:
        st.warning("Applicant lookup needs the Kaggle file. Download cs-training.csv into data/ and run locally (see README).")
    else:
        i = st.number_input("Applicant number (validation set)", 0, len(X_va) - 1, 42)
        r = X_va.iloc[int(i)]; p = p_va[int(i)]
        st.metric("Predicted default risk", f"{p:.1%}", "Approve at 12% cut-off" if p <= 0.12 else "Decline at 12% cut-off",
                  delta_color="normal" if p <= 0.12 else "inverse")
        st.write("**Top factors pushing risk up:** " + (", ".join(reasons(model, r, COLS)) or "none above average"))
        show = r[[c for c in COLS if c in NAMES]].rename(NAMES).to_frame("value")
        st.dataframe(show, width="stretch")
        st.caption("Reasons compare this applicant to an average applicant, using the model's weights. Age is not used.")


with t3:
    st.subheader("What happens to people with no credit history?")
    st.write("Many first-time borrowers in India have no bureau record. To mimic them, I trained the same model **without** any credit-history inputs "
             "(late payments, card usage, number of credit lines).")
    st.dataframe(pd.DataFrame({"Model": ["Full model, no age (used)", "Full model, with age", "No credit history, no age", "No credit history, with age"],
                               "AUC": [0.848, 0.852, 0.592, 0.645]}), hide_index=True, width="stretch")
    st.markdown("- Without credit history the model is **barely better than a coin flip (0.5)**, so a lender can't tell good from bad first-time borrowers.\n"
                "- Age adds only **0.004** AUC to the full model, but **0.05** to the no-history model. **The less a lender knows, the more it leans on personal attributes**, so the fairness risk is highest for people who are already underserved.\n"
                "- Implication: serving new-to-credit users needs **other data** (bank statements, UPI cash flow, rent or utility payments), not a looser cut-off.")

with t4:
    st.subheader("Illustrative starting limit by risk band")
    st.caption("ILLUSTRATION ONLY. Bands from validation-set predicted risk; limits are invented.")
    st.dataframe(pd.DataFrame({"Band": ["A", "B", "C", "D"], "Predicted risk": ["0–2%", "2–4%", "4–8%", "8–12%"],
                               "Actual default rate": ["0.9%", "1.9%", "5.9%", "10.0%"],
                               "Share of applicants": ["23%", "39%", "18%", "10%"],
                               "Starting limit": ["₹1,00,000", "₹75,000", "₹50,000", "₹25,000"]}), hide_index=True, width="stretch")
    st.write("Applicants above 12% risk are declined.")
