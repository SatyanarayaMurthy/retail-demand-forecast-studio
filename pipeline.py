"""CPU retail demand forecasts with chronological model selection and independent holdout."""
import argparse,json,math,sqlite3
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.ensemble import GradientBoostingRegressor,IsolationForest
from sklearn.metrics import mean_absolute_error
NAMES=['lag1','lag7','lag14','mean7','mean28','weekday_sin','weekday_cos','month_sin','month_cos','promotion','holiday']
def demo():
 rng=np.random.default_rng(8);t=np.arange(370);dates=pd.date_range('2023-01-01',periods=len(t));promo=rng.integers(0,2,len(t));holiday=(dates.day==1).astype(int)
 return pd.DataFrame(dict(date=dates,sales=np.maximum(0,100+.1*t+18*np.sin(2*np.pi*t/7)+28*promo+20*holiday+rng.normal(0,8,len(t))),promotion=promo,holiday=holiday))
def retail(path):
 d=pd.read_excel(path,usecols=['InvoiceNo','InvoiceDate','Quantity','UnitPrice'])
 valid=d.Quantity.gt(0)&d.UnitPrice.gt(0)&~d.InvoiceNo.astype(str).str.upper().str.startswith('C')
 d=d.loc[valid].copy();d['date']=pd.to_datetime(d.InvoiceDate).dt.normalize()
 # Endpoints can be partial days; exclude both before aggregation.
 g=d.groupby('date').Quantity.sum();g=g.reindex(pd.date_range(g.index.min(),g.index.max()),fill_value=0).iloc[1:-1]
 return pd.DataFrame(dict(date=g.index,sales=g.values,promotion=0,holiday=0))
def csv_data(path,store=None,family=None):
 d=pd.read_csv(path)
 if 'store_nbr' in d:
  if store is None or family is None:raise ValueError('Favorita input requires --store and --family')
  d=d[(d.store_nbr==store)&(d.family==family)].copy()
  d=d.rename(columns={'onpromotion':'promotion'})
 return d
def validate(d):
 need={'date','sales'}
 if not need<=set(d):raise ValueError('Input requires date and sales')
 d=d.copy();d['date']=pd.to_datetime(d.date,errors='raise').dt.normalize()
 if d.date.isna().any() or d.date.duplicated().any():raise ValueError('Dates must be unique and present')
 d=d.sort_values('date').reset_index(drop=True)
 if len(d)<150 or not d.date.diff().dropna().eq(pd.Timedelta(days=1)).all():raise ValueError('Provide at least 150 contiguous daily observations; missing dates need explicit resolution')
 for c in ('sales','promotion','holiday'):
  if c not in d:d[c]=0
  d[c]=pd.to_numeric(d[c],errors='raise')
  if not np.isfinite(d[c]).all() or (d[c]<0).any():raise ValueError(f'Invalid {c}')
 return d[['date','sales','promotion','holiday']]
def features(hist,date,promo,holiday):
 return [hist[-1],hist[-7],hist[-14],np.mean(hist[-7:]),np.mean(hist[-28:]),math.sin(2*math.pi*date.dayofweek/7),math.cos(2*math.pi*date.dayofweek/7),math.sin(2*math.pi*date.month/12),math.cos(2*math.pi*date.month/12),promo,holiday]
def train(d):
 y=d.sales.to_numpy();X=np.array([features(y[:i],d.date.iloc[i],d.promotion.iloc[i],d.holiday.iloc[i]) for i in range(28,len(d))])
 return GradientBoostingRegressor(n_estimators=130,max_depth=2,learning_rate=.06,loss='huber',random_state=19).fit(X,y[28:])
def forecast(history,future,model=None):
 y=history.sales.tolist();pred=[]
 for r in future.itertuples(index=False):
  value=y[-7] if model is None else float(model.predict([features(y,r.date,r.promotion,r.holiday)])[0])
  value=max(0,float(value));y.append(value);pred.append(value)
 return np.array(pred)
def score(y,p):
 y=np.asarray(y);p=np.asarray(p);nz=y!=0
 return {'MAE':float(np.mean(abs(y-p))),'WAPE_pct':float(100*sum(abs(y-p))/sum(abs(y))) if sum(abs(y)) else None,'MAPE_nonzero_pct':float(100*np.mean(abs((y[nz]-p[nz])/y[nz]))) if nz.any() else None}
def rows(d,p,lo=None,hi=None,actual=True):
 out=[]
 for i,r in enumerate(d.itertuples(index=False)):
  x={'date':r.date.strftime('%Y-%m-%d'),'forecast':round(float(p[i]),3)}
  if actual:x['actual']=float(r.sales)
  if lo is not None:x.update(lower=round(float(lo[i]),3),upper=round(float(hi[i]),3))
  out.append(x)
 return out
def run(d,horizon=30,future=None,source='Synthetic demonstration'):
 d=validate(d)
 if not 7<=horizon<=60 or len(d)<3*horizon+60:raise ValueError('Insufficient data for requested horizon')
 training=d.iloc[:-2*horizon];validation=d.iloc[-2*horizon:-horizon];test=d.iloc[-horizon:];past=d.iloc[:-horizon]
 m=train(training);v={'seasonal_naive':forecast(training,validation),'gradient_boosting':forecast(training,validation,m)}
 val_scores={k:score(validation.sales,p) for k,p in v.items()};chosen=min(v,key=lambda k:val_scores[k]['MAE'])
 m2=train(past);test_predictions={'seasonal_naive':forecast(past,test),'gradient_boosting':forecast(past,test,m2)}
 test_scores={k:score(test.sales,p) for k,p in test_predictions.items()}
 # Empirical validation absolute-error quantile; not advertised as guaranteed conformal coverage.
 radius=float(np.quantile(abs(validation.sales.to_numpy()-v[chosen]),.9,method='higher'));test_p=test_predictions[chosen];lo=np.maximum(0,test_p-radius);hi=test_p+radius
 coverage=float(np.mean((test.sales.to_numpy()>=lo)&(test.sales.to_numpy()<=hi)))
 # Residual anomaly isolation trained on earlier data only; past observed lag7 allowed for retrospective daily flags.
 residual=training.sales-training.sales.shift(7);z=residual.dropna().to_numpy();forest=IsolationForest(contamination=.05,random_state=19).fit(z.reshape(-1,1))
 anomalies=[]
 for idx in test.index:
  e=float(d.sales.iloc[idx]-d.sales.iloc[idx-7]);flag=bool(forest.predict([[e]])[0]==-1)
  if flag:anomalies.append(dict(date=d.date.iloc[idx].strftime('%Y-%m-%d'),actual=float(d.sales.iloc[idx]),weekly_residual=e,context='Promotion/holiday recorded' if d.promotion.iloc[idx] or d.holiday.iloc[idx] else 'Investigate demand, closure, stockout or data issue; cause unknown'))
 if future is None:future=pd.DataFrame(dict(date=pd.date_range(d.date.iloc[-1]+pd.Timedelta(days=1),periods=horizon),promotion=0,holiday=0))
 else:
  future=future.copy();future['date']=pd.to_datetime(future.date,errors='raise').dt.normalize()
  if len(future)!=horizon or not future.date.equals(pd.Series(pd.date_range(d.date.iloc[-1]+pd.Timedelta(days=1),periods=horizon),index=future.index)):raise ValueError('Future calendar must contain consecutive forecast dates')
  for key in ['promotion','holiday']:
   if key not in future:future[key]=0
   future[key]=pd.to_numeric(future[key],errors='raise')
   if not np.isfinite(future[key]).all() or (future[key]<0).any():raise ValueError('Invalid future calendar feature')
 final=train(d);fp=forecast(d,future,final if chosen=='gradient_boosting' else None)
 gain=100*(test_scores['seasonal_naive']['MAE']-test_scores[chosen]['MAE'])/max(test_scores['seasonal_naive']['MAE'],1e-12)
 return {'source':source,'selected':chosen,'horizon':horizon,'training_days':len(training),'validation':val_scores,'holdout':test_scores,'holdout_gain_pct':float(gain),'holdout_interval_coverage':coverage,'interval_radius':radius,'history':[{ 'date':x.date.strftime('%Y-%m-%d'),'sales':float(x.sales)} for x in d.itertuples()], 'holdout_series':rows(test,test_p,lo,hi),'forecast':rows(future,fp,np.maximum(0,fp-radius),fp+radius,False),'anomalies':anomalies,'feature_importance':[{'feature':k,'importance':float(v)} for k,v in sorted(zip(NAMES,final.feature_importances_),key=lambda z:-z[1])] if chosen=='gradient_boosting' else [],'limitations':['Selection uses validation only; holdout never drives selection.','Future promotions and holidays default to zero unless a calendar is supplied.','Intervals use validation residuals and may under-cover.','No inference of causes from anomaly or importance.']}
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path);p.add_argument('--kind',choices=['daily','retail','favorita'],default='daily');p.add_argument('--store',type=int);p.add_argument('--family');p.add_argument('--future',type=Path);p.add_argument('--horizon',type=int,default=30);p.add_argument('--out',type=Path,default=Path('output'));a=p.parse_args()
 d=demo() if not a.input else retail(a.input) if a.kind=='retail' else csv_data(a.input,a.store,a.family);d=validate(d)
 r=run(d,a.horizon,pd.read_csv(a.future) if a.future else None,'Synthetic demonstration' if not a.input else f'Historical {a.kind} source')
 a.out.mkdir(parents=True,exist_ok=True);(a.out/'report.json').write_text(json.dumps(r,indent=2,allow_nan=False))
 with sqlite3.connect(a.out/'analysis.sqlite') as con:
  d.assign(date=d.date.dt.strftime('%Y-%m-%d')).to_sql('daily',con,index=False,if_exists='replace')
  for key in ('forecast','holdout_series','anomalies'):
   table=pd.DataFrame(r[key])
   if not table.empty:table.to_sql(key,con,index=False,if_exists='replace')
   table.to_csv(a.out/f'{key}.csv',index=False)
 print(r['selected'],r['holdout'],r['holdout_gain_pct'])
if __name__=='__main__':main()
