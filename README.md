# Credit Decision Simulator

**Problem:** Where should a lender draw the line between approve and decline, and how does it explain a decline?
**Users:** a risk lead who owns losses, a growth lead who wants more customers, and an applicant who wants a fair, clear reason.
**Product (assumed):** unsecured personal loan, ₹50,000 over 12 months.

![Cut-off policy](docs/screenshots/1_cutoff_policy.png)

## What it does
- **Scores** 150,000 real (US) borrowers with a readable logistic regression model (age excluded).
- **Cut-off slider:** approvals, the default rate among approved customers, good customers rejected and profit at every cut-off.
- **Stress tests:** change the loss per default, or simulate a bad year.
- **Top 3 reasons** behind each applicant's risk.
- **New-to-credit test:** how well can a lender score someone with no credit history?

## Key results
| | Result |
|---|---|
| Model quality | AUC **0.848** validation / **0.851** test |
| Recommended cut-off | **12%** predicted risk: **89.5%** approved, **3.3%** defaults, ₹25.0 lakh profit per 1,000 applicants |
| Profit-maximising cut-off | 10%: 86.5% approved, ₹25.3 lakh (12% gives up about 1% of profit for 3 points more approvals) |
| vs approving everyone | about **+57%** profit (₹15.9 lakh → ₹25.0 lakh per 1,000) |
| Bad year | at 12%, the 4% default ceiling breaks once defaults rise about 20% (at 10%, about 35%) |
| No credit history | AUC falls to **0.59**, near a coin flip |

**Main insight:** the best cut-off depends on your assumptions. Costlier defaults call for a stricter cut-off (₹24k loss → 12%; ₹40k+ → 9%). The profit curve is flat between 8% and 14%, so the real decision is how much growth to buy with how much safety margin.

## Data
[Give Me Some Credit](https://www.kaggle.com/competitions/GiveMeSomeCredit/data) (Kaggle): about 150,000 US borrowers, 6.7% defaulted within 2 years. **The data file is not included** (Kaggle terms). To run locally, download `cs-training.csv` into `data/`. Without it, the app runs from saved validation scores (`artifacts/`), and applicant lookup is disabled.

## Assumptions (invented)
- **Profit per good customer:** ₹4,000
- **Loss per default:** ₹32,000 (about 35% recovered)
- **Guardrail:** at most 4% defaults among approved customers

All three can be changed in the app's sidebar.

## Decisions I made
| Decision | Why / cost |
|---|---|
| **Excluded age** | Added only 0.004 AUC. Not worth a sensitive input. |
| Missing income → median plus a "missing" flag | 20% of rows; they default *less* (5.6% vs 6.9%), so "missing" carries signal |
| Late-payment codes 96/98 → unknown plus a flag | 269 rows of placeholder codes, not real counts |
| Capped extreme utilisation and debt ratio | Keeps all rows without letting broken values distort the model; caps learned on training data only |
| **12% over the profit-maximising 10%** | Growth mode: 27% fewer good customers rejected for about 1% less profit; paired with a trigger to tighten at 3.6% defaults |

## What I tested along the way
- **My hypothesis that 50+ borrowers default more: wrong.** Default falls with age, from 12% in the late 20s to 2% at 70+. Dependents *do* raise risk (5.9% with none → 10.3% with 4+).

## Where it fails / limits
1. **US data:** Indian borrowers, loan sizes and recoveries differ.
2. **Reject inference:** lenders only see outcomes for people they approved.
3. **Proxies:** age is excluded, but other inputs may still act as stand-ins for it. A real launch needs a fairness review.
4. **Profit depends entirely on the stated assumptions.**

## Not in scope
Real lending, final credit decisions, sensitive personal attributes, alternative-data models.

## Docs
- [Policy memo](docs/policy_memo.md)

## Run it
```bash
pip install -r requirements.txt
pytest -q
streamlit run app/streamlit_app.py
```

*This is a teaching simulator. It does not make real credit decisions.*
