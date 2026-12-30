"""Page: Job Intelligence."""
import streamlit as st
import pandas as pd
import plotly.express as px
from security import csv_safe
from security import md_safe
from hiresense import analyze_job_description


def render(ctx):
    aliases = ctx['aliases']
    st.subheader('Job description intelligence')
    st.caption('Convert a job description into a structured, reviewable requirement profile.')
    sample_job = """Junior Data Analyst
    We are looking for a data analyst with 2 years of experience.
    Required skills: Python, SQL, Excel, statistics and data visualization.
    RESPONSIBILITIES
    Build dashboards, clean datasets and communicate insights to stakeholders.
    QUALIFICATIONS
    Bachelor's degree or equivalent experience. Strong analytical and problem-solving skills."""
    jd_text = st.text_area('Paste job description', value=sample_job, height=240)
    if st.button('Analyze job description', type='primary'):
        if len(jd_text.strip()) < 30:
            st.warning('Please provide a more complete job description.')
        else:
            jd = analyze_job_description(jd_text, aliases)
            m1, m2, m3 = st.columns(3)
            m1.metric('Words detected', jd['word_count'])
            m2.metric('Recognized skills', jd['detected_skill_count'])
            m3.metric('Explicit experience', f"{jd['explicit_experience_years']:g} years")
            st.markdown('### Detected skill requirements')
            if jd['detected_skills']:
                st.write(' · '.join(f'`{skill}`' for skill in jd['detected_skills']))
                skill_frame = pd.DataFrame({'Recognized skill': jd['detected_skills'], 'Detected': [1] * len(jd['detected_skills'])})
                st.plotly_chart(px.bar(skill_frame, x='Recognized skill', y='Detected', title='Skills recognized in this job description'), width='stretch')
            else:
                st.info('No skills from the current dictionary were detected. Add terminology to the skill alias dataset if appropriate.')
            left, right = st.columns(2)
            with left:
                st.markdown('**Responsibility evidence**')
                for line in jd['responsibility_evidence']: st.write('• ' + md_safe(line))
                if not jd['responsibility_evidence']: st.caption('No labeled responsibilities section detected.')
            with right:
                st.markdown('**Qualification evidence**')
                for line in jd['qualification_evidence']: st.write('• ' + md_safe(line))
                if not jd['qualification_evidence']: st.caption('No labeled qualifications section detected.')
            st.caption(jd['analysis_method'])
            export = pd.DataFrame([{'Job description words': jd['word_count'], 'Explicit experience years': jd['explicit_experience_years'], 'Detected skills': ', '.join(jd['detected_skills']), 'Responsibilities': ' | '.join(jd['responsibility_evidence']), 'Qualifications': ' | '.join(jd['qualification_evidence'])}])
            st.download_button('Export job analysis CSV', csv_safe(export), 'hiresense_job_intelligence.csv', 'text/csv')
