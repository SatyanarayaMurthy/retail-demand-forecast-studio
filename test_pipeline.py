import unittest,json,sqlite3
from pathlib import Path
import numpy as np,pandas as pd
from pipeline import demo,validate,run,forecast,train,score
from streamlit.testing.v1 import AppTest
class Tests(unittest.TestCase):
 def test_validation(self):
  d=demo()
  for bad in [d.iloc[:-1].drop(index=3),pd.concat([d,d.iloc[:1]]),d.assign(sales=-1)]:
   with self.assertRaises(ValueError):validate(bad)
 def test_forecast_leakage(self):
  d=validate(demo());a=d.iloc[:-30];b=d.iloc[-30:];m=train(a)
  self.assertTrue(np.allclose(forecast(a,b,m),forecast(a,b.assign(sales=999999),m)))
 def test_evaluation(self):
  r=run(demo());self.assertIn(r['selected'],r['validation']);self.assertEqual(len(r['forecast']),30)
  self.assertTrue(all(0<=x['lower']<=x['forecast']<=x['upper'] for x in r['forecast']))
  self.assertLessEqual(r['validation'][r['selected']]['MAE'],r['validation']['seasonal_naive']['MAE'])
 def test_sql(self):
  r=json.loads(Path('output/report.json').read_text())
  with sqlite3.connect('output/analysis.sqlite') as c:
   self.assertEqual(c.execute('select count(*) from forecast').fetchone()[0],30)
   self.assertAlmostEqual(c.execute('select avg(abs(actual-forecast)) from holdout_series').fetchone()[0],r['holdout'][r['selected']]['MAE'],places=2)
 def test_ui(self):
  a=AppTest.from_file('app.py',default_timeout=30).run();self.assertFalse(a.exception,a.exception);self.assertEqual(len(a.metric),4);a.slider[0].set_value(60).run();self.assertFalse(a.exception,a.exception)
