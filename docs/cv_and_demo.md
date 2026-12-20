# CV line
**Credit Decision Simulator (fintech PM project):** Built a credit-risk scorecard on 150,000 borrowers (AUC 0.85) and chose a personal-loan approval policy that trades growth against risk: 89.5% approval at 3.3% defaults, about 57% more profit than approving everyone, with stress tests and a monitoring trigger. Showed that without credit history the model falls to near-random (AUC 0.59), quantifying the new-to-credit gap.

# 60-second demo script
**0–10 s:** "Every lender has to decide where to draw the line between approve and decline. That's a growth-versus-risk trade-off, and it's a PM call."
**10–25 s (slider):** "The model gives each applicant a default risk. Move the cut-off: approvals go up, defaults go up, and profit peaks around 10%."
**25–40 s:** "The curve is flat from 8 to 14%, so I chose 12%: 3 more approvals per 100 for about 1% less profit."
**40–50 s (sidebar, bad year +25%):** "But in a bad year, 12% breaks my 4% default ceiling, so the policy includes a trigger to tighten."
**50–60 s (Tab 3):** "And for first-time borrowers with no credit history, the model is nearly a coin flip. That's why new-to-credit users in India need alternative data, not a looser cut-off."
