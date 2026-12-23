import json
from pathlib import Path
import pandas as pd,streamlit as st,plotly.graph_objects as go
st.set_page_config(page_title='Demand forecast studio',layout='wide')
st.title('Demand forecast studio')
p=Path('output/report.json')
if not p.exists():p=Path('reports/report.json')
if not p.exists():st.error('Run python pipeline.py first.');st.stop()
r=json.loads(p.read_text());st.info(r['source'])
c=st.columns(4);c[0].metric('Selected model',r['selected'].replace('_',' '));c[1].metric('Holdout MAE',f"{r['holdout'][r['selected']]['MAE']:,.1f}");c[2].metric('Improvement vs naive',f"{r['holdout_gain_pct']:.1f}%");c[3].metric('Interval coverage',f"{r['holdout_interval_coverage']:.0%}")
tab=st.tabs(['Forecast','Backtest','Anomalies & drivers'])
def plot(t,actual=False):
 f=go.Figure();f.add_trace(go.Scatter(x=t.date,y=t.upper,line=dict(width=0),showlegend=False));f.add_trace(go.Scatter(x=t.date,y=t.lower,fill='tonexty',line=dict(width=0),name='Empirical interval'));f.add_trace(go.Scatter(x=t.date,y=t.forecast,name='Forecast'))
 if actual:f.add_trace(go.Scatter(x=t.date,y=t.actual,name='Observed'))
 st.plotly_chart(f,width='stretch')
with tab[0]:
 n=st.slider('Historical days',30,min(180,len(r['history'])),90);st.line_chart(pd.DataFrame(r['history']).tail(n).set_index('date').sales);plot(pd.DataFrame(r['forecast']));st.dataframe(pd.DataFrame(r['forecast']),width='stretch')
with tab[1]:
 st.dataframe(pd.DataFrame(r['holdout']).T,width='stretch');plot(pd.DataFrame(r['holdout_series']),True);st.caption('Model chosen on earlier validation window, not holdout.')
with tab[2]:
 st.dataframe(pd.DataFrame(r['anomalies']),width='stretch')
 if r['feature_importance']:st.bar_chart(pd.DataFrame(r['feature_importance']).set_index('feature').importance)
 else:st.info('Selected seasonal naive baseline has no learned feature importances.')
st.download_button('Export forecast evidence',json.dumps(r,indent=2),'forecast-report.json')
for x in r['limitations']:st.caption(x)
