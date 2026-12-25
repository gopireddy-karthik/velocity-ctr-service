-- Position 1 beats position 0 overall. Does it still win inside apps and inside websites?
SELECT CASE WHEN app_id = 'ecad2386' THEN 'website' ELSE 'app' END AS channel,
       banner_pos,
       COUNT(*)                     AS impressions,
       ROUND(100.0 * AVG(click), 2) AS ctr_pct
FROM impressions
GROUP BY channel, banner_pos
HAVING COUNT(*) >= 1000
ORDER BY channel, banner_pos;
