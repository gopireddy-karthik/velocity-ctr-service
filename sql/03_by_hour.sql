-- Which hours of the day get the most clicks?
SELECT hour_of_day,
       COUNT(*)                     AS impressions,
       ROUND(100.0 * AVG(click), 2) AS ctr_pct
FROM impressions
GROUP BY hour_of_day
ORDER BY hour_of_day;
