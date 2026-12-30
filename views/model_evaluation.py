"""Page: Model Evaluation."""
import streamlit as st
import pandas as pd
import plotly.express as px
from security import csv_safe
from hiresense import evaluate


def render(ctx):
    st.subheader('Offline model evaluation')
    split=st.selectbox('Evaluation split',['validation','test'],index=1,key='eval_split')
    model_choice=st.radio('Model configuration',['Balanced (50/30/20)','Validation experiment (10/10/80)'],horizontal=True,key='eval_model')
    weights=(0.50,0.30,0.20) if model_choice.startswith('Balanced') else (0.10,0.10,0.80)
    with st.spinner('Computing rankings and NDCG@5...'):
        rows,metrics=evaluate(split,weights)
    c1,c2=st.columns(2); c1.metric('Mean NDCG@5',f"{sum(metrics.values())/len(metrics):.4f}"); c2.metric('Jobs evaluated',len(metrics))
    st.dataframe(pd.DataFrame([{'Job ID':k,'NDCG@5':v} for k,v in metrics.items()]),width='stretch',hide_index=True)
    st.plotly_chart(px.bar(x=list(metrics.keys()),y=list(metrics.values()),labels={'x':'Job ID','y':'NDCG@5'},range_y=[0,1],title=f'{split.title()} ranking quality'),width='stretch')
    st.download_button('Download evaluation predictions',csv_safe(pd.DataFrame(rows)),f'{split}_predictions.csv','text/csv')
    st.warning('Relevance grades are used only to calculate evaluation metrics. They are never model inputs. The test split is not used for model fitting.')
