"""Page: Overview."""
import streamlit as st
import pandas as pd
import plotly.express as px
import recruitment_db as rdb


def render(ctx):
    resumes = ctx['resumes']
    jobs = ctx['jobs']
    aliases = ctx['aliases']
    allowed = ctx['allowed']
    st.subheader('Recruitment intelligence at a glance')
    c1,c2,c3,c4=st.columns(4)
    stored_candidates = rdb.list_candidates()
    c1.metric('Sample resumes',len(resumes)); c2.metric('Job openings',len(jobs)); c3.metric('Tracked candidates',len(stored_candidates) if allowed('manage_candidates') else '—'); c4.metric('Skill aliases',len(aliases))
    st.markdown('### Job descriptions')
    st.dataframe(pd.DataFrame([{'Job ID':j['job_id'],'Role':j['title'],'Required skills':j['required_skills'].replace('|',', '),'Minimum experience':f"{j['minimum_years']} years"} for j in jobs]),width='stretch',hide_index=True)
    split_counts=pd.DataFrame(resumes).groupby('split').size().reset_index(name='Candidates')
    st.plotly_chart(px.bar(split_counts,x='split',y='Candidates',title='Dataset split'),width='stretch')
    st.info('The supplied dataset contains 30 fictional anonymous resumes and four sample roles. Recruiter-created jobs and uploaded candidate summaries are stored locally in SQLite.')
    if stored_candidates and allowed('manage_candidates'):
        status_df = pd.DataFrame(stored_candidates).groupby('status').size().reset_index(name='Candidates')
        st.markdown('### Recruitment pipeline')
        st.plotly_chart(px.bar(status_df, x='status', y='Candidates', title='Candidates by pipeline stage'), width='stretch')
