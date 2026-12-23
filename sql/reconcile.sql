SELECT count(*) AS days, sum(sales) AS observed_units FROM daily;
SELECT count(*) AS future_days, sum(forecast) AS projected_units FROM forecast;
SELECT avg(abs(actual-forecast)) AS holdout_mae FROM holdout_series;
