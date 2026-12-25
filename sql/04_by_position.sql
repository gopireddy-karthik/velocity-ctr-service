-- Which ad positions work best? HAVING hides positions with too few views to trust.
SELECT banner_pos,
       COUNT(*)                     AS impressions,
       ROUND(100.0 * AVG(click), 2) AS ctr_pct
FROM impressions
GROUP BY banner_pos
HAVING COUNT(*) >= 1000
ORDER BY ctr_pct DESC;
