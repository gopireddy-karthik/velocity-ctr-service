-- Ads run inside mobile apps or on websites. Web traffic carries one placeholder app_id.
SELECT CASE WHEN app_id = 'ecad2386' THEN 'website' ELSE 'app' END AS channel,
       COUNT(*)                     AS impressions,
       ROUND(100.0 * AVG(click), 2) AS ctr_pct
FROM impressions
GROUP BY channel
ORDER BY ctr_pct DESC;
