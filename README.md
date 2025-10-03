# Coupons Dataset — Key Insights
Jupyter notebook: https://github.com/csdmichael/AIML-PracticalApp-WillCustomerAcceptCoupon/blob/main/prompt.ipynb

## Data Cleaning
- Removed 74 duplicate rows.
- No missing values in the outcome (`Y`) or coupon type.
- Large gaps in unrelated fields (e.g., car ownership, bar frequency), but these were not critical for coupon acceptance analysis.

## Overall Acceptance
- About **57% of all coupons were accepted**.
- About **43% were rejected**.

## Bar Coupons
- Acceptance was lower for Bar coupons compared to all coupons:
  - **41% accepted**
  - **59% rejected**

## Customer Segments
When we compared different groups, acceptance rates for Bar coupons stayed the same across:
- Frequent bar visitors (>3 times/month) vs. infrequent (≤3 times/month)
- Over age 25 and frequent bar visitors vs. others
- Passengers not kids & occupations outside farming/fishing vs. others

This suggests Bar coupon acceptance in this dataset is **not strongly influenced by age, bar frequency, or companions**.

## Hypothesis
Bar coupons may appeal to a narrower audience overall. While general coupons had higher acceptance (57%), Bar coupons only reached ~41%. This points to Bar coupons being **less attractive** and possibly requiring **more targeted marketing or higher-value offers** to improve uptake.

## Next Steps
1. Run logistic regression including all attributes (e.g., time of day, income, marital status).
2. Consider targeted A/B testing to identify which groups truly respond to Bar coupons.
