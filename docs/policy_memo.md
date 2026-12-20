# Credit policy memo: personal loan approval cut-off

**Author:** Avilash Hazra · **Date:** 20 Dec 2026
**Product:** unsecured personal loan, ₹50,000 over 12 months
**Important:** this is a teaching simulator built on public US data (Give Me Some Credit, Kaggle). It does not make real credit decisions.

## Recommendation
**Approve applicants whose predicted default risk is 12% or less.** Tighten to **10%** if the default rate among approved customers trends above 3.6%.

| | 10% (max profit) | **12% (recommended)** |
|---|---|---|
| Approved | 86.5% | **89.5%** |
| Default rate among approved | 3.0% | **3.3%** |
| Good customers rejected | 10.0% | **7.3%** |
| Profit per 1,000 applicants | ₹25.3 lakh | **₹25.0 lakh** |
| Applicants with no income stated, approved | 90.9% | **92.1%** |

Validation set, 30,000 applicants. The test set, checked once at the end, gave the same picture: 89.3% approved, 3.3% defaults, ₹25.0 lakh.

**Why 12% over 10%:** the business is in growth mode. 12% approves 3 more applicants in every 100 and rejects 27% fewer good customers, for about 1% less profit. Profit is nearly flat between 8% and 14%, so the loosening is cheap.

## Assumptions (invented, change them in the app)
- **Profit per good customer: ₹4,000.** About 8% of the loan, after funding and operating costs.
- **Loss per default: ₹32,000.** About 35% recovered.
- **Guardrail:** the default rate among approved customers must stay at 4% or below.

## Model
- Logistic regression: readable, and each decision can be explained.
- **Validation AUC 0.848; test AUC 0.851.**
- **Age excluded.** It added only 0.004 AUC, not enough to justify using a sensitive input. In real lending I would check the rules on age before using it.
- **Cleaning:**
  - Missing income (20% of rows): filled with the median, plus a "missing" flag. These applicants default *less* (5.6% vs 6.9%).
  - Codes 96/98 in the late-payment columns: treated as unknown and flagged.
  - Extreme values: utilisation capped at 2.5; debt ratio capped at its 99th percentile, learned on training data only.
- **Split:** 60% train, 20% validation, 20% test, each with the same share of defaults. The cut-off was chosen on validation and reported once on test.

## Sensitivity: how the best cut-off moves
| Loss per default | Profit-maximising cut-off | Approved |
|---|---|---|
| ₹24,000 (better recovery) | 12% | 89.5% |
| ₹32,000 (base) | 10% | 86.5% |
| ₹40,000–48,000 (worse recovery) | 9% | 83.5% |

**Link to collections:** if collections bring the loss per default down to about ₹24,000, 12% becomes the most profitable cut-off, not just the growth choice. The recommendation pairs the looser cut-off with investment in recovery.

## Stress test: a bad year
| Defaults rise by | At 12%: default rate among approved | Guardrail |
|---|---|---|
| +20% | about 4.0% | **breached** |
| +25% | 4.2% | breached |
| +50% | 5.0% | breached |

At 10% the guardrail holds until defaults rise by about 35%. **12% has a thinner safety margin.** That is the price of growth, and it is why the monitoring trigger below matters.

## What I'd monitor
- **Default rate among approved customers, monthly.** If it goes above 3.6%, tighten to 10%. If it goes above 4.0%, tighten further and review.
- **Applicant mix drift:** alert if income, utilisation or late-payment patterns shift. This is v3 on the roadmap.
- **Approval rate for applicants with no stated income:** it must not collapse.

## Explaining declines
Each applicant gets the three factors that pushed their risk up most compared with an average applicant, for example *"payments 30–59 days late, credit card usage, payments 90+ days late."* Late payments and high card usage dominate.

## Finding for India: new-to-credit borrowers
Trained without credit history (only income, debt, dependents, number of loans), **the model's AUC falls to 0.59**, barely better than a coin flip. Lenders that rely on bureau data cannot separate good from bad first-time borrowers. Without credit history, age jumps in importance (+0.05 AUC, against +0.004 with full history): **the less a lender knows, the more it leans on personal attributes.** Serving these users needs alternative data, such as bank statements, UPI cash flow or rent payments, not a looser cut-off.

## Risks and limits
- **US data.** Indian borrower behaviour, loan sizes and recoveries differ.
- **Reject inference.** A real lender only sees repayments from people it approved, so a model trained on that history can be wrong about the people it declined.
- **The model can drift.** Patterns change across economic cycles.
- **Fairness.** Age is excluded, but other inputs can still act as proxies for it. A real launch would need a fairness review.
- **The profit numbers rest entirely on the stated assumptions.**

## Roadmap
- **v2:** compare with a tree model, and check whether its accuracy gain is worth losing explainability.
- **v3:** monitoring and alerts on applicant mix and default trends.
