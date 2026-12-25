-- Is CTR steady from day to day?
SELECT day,
       COUNT(*)                     AS impressions,
       ROUND(100.0 * AVG(click), 2) AS ctr_pct
FROM impressions
GROUP BY day
ORDER BY day;
