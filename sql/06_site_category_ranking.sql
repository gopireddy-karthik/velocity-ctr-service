-- Rank website categories by CTR and show each one's share of web traffic.
-- A CTE (the WITH block) is a named temporary result; OVER () is a window function.
WITH by_category AS (
    SELECT site_category,
           COUNT(*)   AS impressions,
           AVG(click) AS ctr
    FROM impressions
    WHERE app_id = 'ecad2386'
    GROUP BY site_category
)
SELECT RANK() OVER (ORDER BY ctr DESC) AS ctr_rank,
       site_category,
       impressions,
       ROUND(100.0 * impressions / SUM(impressions) OVER (), 1) AS traffic_share_pct,
       ROUND(100.0 * ctr, 2)                                    AS ctr_pct
FROM by_category
WHERE impressions >= 1000
ORDER BY ctr_rank;
