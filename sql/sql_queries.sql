-- ============================================================
-- Phase 2: EDA & SQL Deep Dive
-- Dataset: UCI Default of Credit Card Clients
-- Tool: SQLite
-- ============================================================

-- 1. Default rate by repayment status (PAY_0 = September)
--    Higher past-due status = higher default rate
SELECT
    PAY_0 AS repayment_sept,
    COUNT(*) AS total_loans,
    SUM(default_payment) AS total_defaults,
    ROUND(AVG(default_payment) * 100, 2) AS default_rate_pct
FROM loans
GROUP BY PAY_0
ORDER BY PAY_0;

-- 2. Default rate by education level
--    1=graduate, 2=university, 3=high school, 4=others
SELECT
    EDUCATION,
    COUNT(*) AS total,
    SUM(default_payment) AS defaults,
    ROUND(AVG(default_payment) * 100, 2) AS default_rate_pct
FROM loans
GROUP BY EDUCATION
ORDER BY default_rate_pct DESC;

-- 3. Default rate by marriage status
--    1=married, 2=single, 3=others
SELECT
    MARRIAGE,
    COUNT(*) AS total,
    SUM(default_payment) AS defaults,
    ROUND(AVG(default_payment) * 100, 2) AS default_rate_pct
FROM loans
GROUP BY MARRIAGE
ORDER BY default_rate_pct DESC;

-- 4. Default rate by gender
SELECT
    CASE WHEN SEX = 1 THEN 'male' WHEN SEX = 2 THEN 'female' END AS gender,
    COUNT(*) AS total,
    SUM(default_payment) AS defaults,
    ROUND(AVG(default_payment) * 100, 2) AS default_rate_pct
FROM loans
GROUP BY SEX;

-- 5. Average credit limit for defaulters vs non-defaulters
SELECT
    default_payment,
    COUNT(*) AS count,
    ROUND(AVG(LIMIT_BAL), 0) AS avg_credit_limit,
    ROUND(MIN(LIMIT_BAL), 0) AS min_limit,
    ROUND(MAX(LIMIT_BAL), 0) AS max_limit
FROM loans
GROUP BY default_payment;

-- 6. Average age for defaulters vs non-defaulters
SELECT
    default_payment,
    COUNT(*) AS count,
    ROUND(AVG(AGE), 1) AS avg_age,
    MIN(AGE) AS min_age,
    MAX(AGE) AS max_age
FROM loans
GROUP BY default_payment;

-- 7. Default rate by age group
SELECT
    CASE
        WHEN AGE < 25 THEN '18-24'
        WHEN AGE BETWEEN 25 AND 34 THEN '25-34'
        WHEN AGE BETWEEN 35 AND 44 THEN '35-44'
        WHEN AGE BETWEEN 45 AND 54 THEN '45-54'
        WHEN AGE BETWEEN 55 AND 64 THEN '55-64'
        ELSE '65+'
    END AS age_group,
    COUNT(*) AS total,
    SUM(default_payment) AS defaults,
    ROUND(AVG(default_payment) * 100, 2) AS default_rate_pct
FROM loans
GROUP BY age_group
ORDER BY age_group;

-- 8. Average bill amount for defaulters vs non-defaulters (Sept = BILL_AMT1)
SELECT
    default_payment,
    COUNT(*) AS count,
    ROUND(AVG(BILL_AMT1), 0) AS avg_bill_sept,
    ROUND(AVG(BILL_AMT2), 0) AS avg_bill_aug,
    ROUND(AVG(BILL_AMT3), 0) AS avg_bill_jul
FROM loans
GROUP BY default_payment;

-- 9. Average payment amount for defaulters vs non-defaulters (Sept = PAY_AMT1)
SELECT
    default_payment,
    COUNT(*) AS count,
    ROUND(AVG(PAY_AMT1), 0) AS avg_payment_sept,
    ROUND(AVG(PAY_AMT2), 0) AS avg_payment_aug,
    ROUND(AVG(PAY_AMT3), 0) AS avg_payment_jul
FROM loans
GROUP BY default_payment;

-- 10. Distribution of repayment delay status across all months
--     Positive values = days past due
SELECT
    'PAY_0' AS month, PAY_0 AS status, COUNT(*) AS count
FROM loans GROUP BY PAY_0
UNION ALL
SELECT 'PAY_2', PAY_2, COUNT(*) FROM loans GROUP BY PAY_2
UNION ALL
SELECT 'PAY_3', PAY_3, COUNT(*) FROM loans GROUP BY PAY_3
ORDER BY month, status;

-- 11. Total exposure (sum of credit limit) by gender
SELECT
    CASE WHEN SEX = 1 THEN 'male' WHEN SEX = 2 THEN 'female' END AS gender,
    COUNT(*) AS borrowers,
    ROUND(SUM(LIMIT_BAL), 0) AS total_exposure,
    ROUND(AVG(LIMIT_BAL), 0) AS avg_exposure
FROM loans
GROUP BY SEX;

-- 12. Default rate by credit limit quartile
SELECT
    CASE
        WHEN LIMIT_BAL < 50000 THEN 'Q1: <50k'
        WHEN LIMIT_BAL BETWEEN 50000 AND 139999 THEN 'Q2: 50k-140k'
        WHEN LIMIT_BAL BETWEEN 140000 AND 239999 THEN 'Q3: 140k-240k'
        ELSE 'Q4: 240k+'
    END AS limit_band,
    COUNT(*) AS total,
    SUM(default_payment) AS defaults,
    ROUND(AVG(default_payment) * 100, 2) AS default_rate_pct
FROM loans
GROUP BY limit_band
ORDER BY limit_band;

-- 13. Risk concentration: how many defaults come from high-risk groups?
--     High risk = PAY_0 > 0 (at least 1 month past due)
SELECT
    CASE WHEN PAY_0 > 0 THEN 'High Risk (past due)' ELSE 'Low Risk (current)' END AS risk_group,
    COUNT(*) AS total,
    SUM(default_payment) AS defaults,
    ROUND(AVG(default_payment) * 100, 2) AS default_rate_pct
FROM loans
GROUP BY risk_group;

-- 14. Correlation summary: average default_payment by PAY_0 severity
SELECT
    CASE
        WHEN PAY_0 <= 0 THEN 'On time / early'
        WHEN PAY_0 = 1 THEN '1 month past due'
        WHEN PAY_0 = 2 THEN '2 months past due'
        WHEN PAY_0 >= 3 THEN '3+ months past due'
    END AS delinquency_level,
    COUNT(*) AS total,
    ROUND(AVG(default_payment) * 100, 2) AS default_rate_pct,
    ROUND(AVG(LIMIT_BAL), 0) AS avg_credit_limit
FROM loans
GROUP BY delinquency_level
ORDER BY default_rate_pct DESC;

-- 15. Portfolio summary by education level (for stakeholder reporting)
SELECT
    CASE
        WHEN EDUCATION = 1 THEN 'Graduate school'
        WHEN EDUCATION = 2 THEN 'University'
        WHEN EDUCATION = 3 THEN 'High school'
        WHEN EDUCATION = 4 THEN 'Others'
        ELSE 'Unknown'
    END AS education_group,
    COUNT(*) AS borrower_count,
    ROUND(SUM(LIMIT_BAL), 0) AS total_credit_extended,
    ROUND(AVG(LIMIT_BAL), 0) AS avg_credit_limit,
    ROUND(SUM(default_payment) * 100.0 / COUNT(*), 2) AS default_rate_pct,
    ROUND(AVG(AGE), 1) AS avg_age
FROM loans
GROUP BY EDUCATION
ORDER BY default_rate_pct DESC;
