# Executive summary, v2: random-forest fairness audit (train NC 2021-24, test NC/SC/TX 2025)

*Source: `notebooks/rf_fairness_audit.ipynb`. Section numbers refer to it. Drafted with AI help to brief the team.
This is not report text: the Interpretation, Discussion and Conclusion sections must be written in our own words.*

## What changed from v1
- **New design (team decision):** one forest trained on NC 2021-2024 (755,570 home-purchase applications). It scores
  2025 applications in NC (168k), SC (98k) and TX (442k) without refitting.
- **No duplicate models:** the logistic baseline and the price forest are gone. Approval-vs-baseline comparisons now
  point to Justin's notebook, and price and the cost of lender choice point to Jimmy's model.
- **New: average applicant (3.5).** It's built from the NC 2021-24 medians. Each lender's NC 2021-24 behavior is used
  to predict how it treats similar applicants in 2025. The full run takes about 18 minutes on 2 cores.

## What only the random forest adds (and what it found)
**1. A yardstick that holds up on unseen years and states (2.3-2.4).**

| | NC 2021-24 (out-of-fold) | NC 2025 | SC 2025 | TX 2025 |
|---|---|---|---|---|
| ROC-AUC | 0.9043 | 0.8993 | 0.9068 | 0.8950 |
| Brier | 0.0545 | 0.0577 | 0.0689 | 0.0729 |

Predicted vs actual approval is 86.0% vs 86.3% in NC, 82.0% vs 81.1% in SC, and 81.7% vs 81.6% in TX. Debt-to-income
still dominates the prediction on 2025 data.

**2. One finding that repeats across states (3.2).** Raw Black-White approval gaps in 2025 differ a lot by state:
−18.3 points in NC, −28.6 in SC and −11.8 in TX. After the yardstick removes application risk, they converge to
**−5.5, −5.3 and −5.6**. Most of the difference between states is the applicants' risk mix. A gap of about 5 points
is left in every state. In NC this remaining gap is larger in 2025 (−5.5) than in 2021-24 (−3.8). Other comparisons:
- Hispanic applicants: −1.8 to −3.9 points after adjustment.
- Female vs male: close to zero everywhere (−1.1 to +0.1).
- Applicants 62+: approved 1.3-2.2 points *more* than predicted in every sample.

**3. Lender-level gaps are partly a stable trait of the lender (3.3-3.4).**
- 190 NC lenders have a fairness index. For 61 of them the 95% interval lies entirely below zero, and for 8 entirely
  above.
- Each lender's 2021-24 index predicts its index on unseen 2025 data: Spearman 0.55 in NC, 0.52 in SC and 0.37 in TX.
  Race and ethnicity gaps repeat (0.41, 0.46). Sex gaps barely do (0.16).
- Regions Bank stays low in 2025 (−3.4 to −3.2 points). First Bank and M/I Financial stay positive. Click N' Close flips
  sign. Credit Human, a manufactured-home lender, moves toward zero.
- Planted test: a planted disparity of about 8 points moves a typical lender into the bottom 12 of 179. A planted
  disparity of about 4 points is only sometimes flagged.

**4. The average applicant (3.5).** The median NC applicant ($265k conventional loan, LTV 90, DTI 38, income $92k)
has a market approval chance of 95.3%. Across 151 lenders it ranges from 55% to over 99%.
- **Predictions hold up in 2025:** for applicants scored like the average applicant, the 2021-24 lender predictions
  rank lenders' actual 2025 approval rates with Spearman 0.66 in NC, 0.64 in SC and 0.71 in TX. The average error is
  3-4 points.
- **The best lender depends on the applicant:** the lender ranking for the average applicant and for a stretched one
  (LTV 95, DTI 55) are almost unrelated (Spearman 0.07, 21 lenders).

## How the three models fit together
| Shared question | Justin (logistic) | Jimmy (linear price) | Random forest |
|---|---|---|---|
| Does the lender matter beyond the application? | Lender coefficients alone move the average applicant from 8% to 99% approval | Lender price levels and slopes improve fit | Adding the lender raises AUC from 0.905 to 0.933, and average-applicant approval runs from 55% to 99% |
| Do demographics add predictive power? | Accuracy +0.0008 | Not used as inputs (age is an input) | AUC +0.002. But 61 of 190 lenders show a negative risk-adjusted gap |
| Does one lender ranking fit everyone? | One shift per lender, so yes by design | No: lender slopes change the cheapest lender | No: average vs stretched ranking Spearman 0.07 |
| Does NC transfer to SC/TX? | AUC 0.81 / 0.79 / 0.79; over-predicts TX approval (83.5% vs 78.7%) | NC-trained lender effects tested on SC/TX | AUC 0.90 / 0.91 / 0.90; level off by 1 point or less |

**Cross-check of lenders.** Take Justin's 20 most-approving lenders for his average applicant. 12 are scored in the
forest's average-applicant ranking, where they sit at the 86th percentile on average. His 20 least-approving lenders
sit at the 4th percentile (5 scored). Credit Human appears near the bottom of both. Two different models on different
samples agree on *who is generous*.

**The finding that joins them: generosity is not fairness.** On the fairness index, Justin's generous lenders sit at
only the 73rd percentile on average and his strict lenders at the 43rd. Northpointe Bank and Primary Residential
Mortgage are among his most generous but rank below the median on fairness. "Will this lender approve me?" (Justin),
"what will it cost?" (Jimmy) and "does it treat comparable applicants alike?" (RF) are three separate questions, and
each needs its own answer.

## Contradictions and issues between our approaches (to resolve or state in the report)
1. **Different samples.** Justin's model includes all loan purposes (refinance, home improvement and others) with
   `loan_purpose` as an input. The forest and Jimmy's model use home purchase only. So approval rates (75-84% vs
   85-88%), AUCs and average applicants ($205k at LTV 78 vs $265k at LTV 90) are not directly comparable.
2. **Three lender rules:** at least 100 decided applications of any purpose (Justin), at least 100 decided
   home-purchase applications (RF), and at least 100 *originations* per lender-year (Jimmy). The lender lists differ.
3. **Years:** Jimmy's settings still say 2025 is "left out by team decision", which conflicts with the new design to
   test on 2025. His SC/TX test also loads SC/TX 2021-2023, which are not extracted in the repo.
4. **Inputs that touch fairness:** Jimmy's price model uses tract minority share and applicant age as inputs. The
   forest leaves both out on purpose. So his lender price effects are measured *after* neighborhood race and age,
   while the forest's gaps are not. A lender that charges more in minority tracts would look neutral in his model.
5. **Metrics:** Justin's main metric is accuracy at a 0.5 cutoff (84%; only 34% of denials caught). With about 80%
   of applications approved, approving everyone already scores about 80%. The forest uses AUC and Brier. Use AUC to
   compare the two.
6. **Reported number to double-check:** Justin's text gives the average applicant a 77% approval chance, while the
   printed output shows 83.6%.
7. **Shared data folder:** Jimmy's `prep` step writes smaller parquet files to the same `data/pq` paths. Running it
   there would overwrite the extracts the forest needs (see the README).

## Limits
Public HMDA has no credit scores, so gaps are *unexplained disparities*, not proof of discrimination. Each
application is seen at only one lender, chosen by the applicant. Lender names come from the NC 2024 list, so other
lenders show their LEI.
