-- How big is the sample, and how often does anyone click?
-- click is 0 or 1, so AVG(click) is the click-through rate (CTR).
SELECT COUNT(*)                    AS impressions,
       SUM(click)                  AS clicks,
       ROUND(100.0 * AVG(click), 2) AS ctr_pct,
       MIN(day)                    AS first_day,
       MAX(day)                    AS last_day
FROM impressions;
