"""Page: Talent Pool Insights."""
import streamlit as st
import pandas as pd
import plotly.express as px
from security import csv_safe
from hiresense import rank_candidates
from hiresense import build_skill_gap_report
from views.common import show_profile_insights


def render(ctx):
    resumes = ctx['resumes']
    jobs = ctx['jobs']
    aliases = ctx['aliases']
    st.subheader('Talent pool skill-gap intelligence')
    st.caption('Explore how parser-detected required skills are distributed across a candidate pool. This view does not change rankings or infer proficiency.')
    insight_job = st.selectbox('Select target role', jobs, format_func=lambda x: f"{x['job_id']} — {x['title']}", key='insights_job')
    insight_split = st.selectbox('Candidate dataset split', ['train', 'validation', 'test', 'all'], index=3, key='insights_split')
    insight_pool = resumes if insight_split == 'all' else [r for r in resumes if r['split'] == insight_split]
    insight_ranked = rank_candidates(insight_job, insight_pool, aliases, (0.50, 0.30, 0.20))
    report = build_skill_gap_report(insight_ranked)
    m1, m2, m3 = st.columns(3)
    m1.metric('Candidates analysed', report['candidate_count'])
    m2.metric('Required skills tracked', report['skill_count'])
    m3.metric('Role minimum experience', f"{float(insight_job.get('minimum_years', 0) or 0):g} yrs")
    if report['summary']:
        gap_df = pd.DataFrame(report['summary'])
        st.markdown('### Required-skill supply and gaps')
        st.plotly_chart(px.bar(gap_df, x='Required skill', y='Coverage rate (%)', range_y=[0, 100],
                               title='Share of candidates with each required skill detected', text='Coverage rate (%)'),
                        width='stretch')
        st.dataframe(gap_df, width='stretch', hide_index=True)
        st.download_button('Download skill-gap report', csv_safe(gap_df), 'hiresense_skill_gap_report.csv', 'text/csv')
        st.markdown('### Candidate-to-skill coverage matrix')
        matrix_df = pd.DataFrame(report['matrix'])
        st.dataframe(matrix_df, width='stretch', hide_index=True)
        st.download_button('Download candidate skill matrix', csv_safe(matrix_df), 'hiresense_candidate_skill_matrix.csv', 'text/csv')
        st.markdown('### Candidate evidence review')
        selected_candidate = st.selectbox('Choose candidate', [x['resume_id'] for x in insight_ranked], key='insight_candidate')
        selected_record = next(x for x in insight_ranked if x['resume_id'] == selected_candidate)
        a, b, c = st.columns(3)
        a.metric('Fit estimate', f"{selected_record['score']:.1f}/100")
        b.metric('Detected skill coverage', f"{selected_record['skill_coverage_score']:.1f}%")
        c.metric('Evidence completeness', f"{selected_record.get('profile_analysis', {}).get('evidence_completeness_score', 0):.1f}%")
        st.write('**Detected required skills:**', ', '.join(selected_record['matched_skills']) or 'None detected')
        st.write('**Not detected in extracted text:**', ', '.join(selected_record['missing_skills']) or 'None')
        show_profile_insights(selected_record.get('profile_analysis', {}))
    else:
        st.info('No required skills were found for this job profile. Add required skills to the job opening to build a skill-gap report.')
    st.warning(report['methodology'] + ' Review original resumes and extraction quality before interpreting gaps. Use fictional or consented demo data only.')
