"""Page: Candidate Match Lab."""
import streamlit as st
import pandas as pd
from pathlib import Path
from security import csv_safe
from hiresense import rank_candidates
from hiresense import draft_outreach
from hiresense import extract_text_from_upload
from hiresense import build_candidate_match_brief
from hiresense import generate_interview_kit
from views.common import show_profile_insights
from views.common import unique_name


def render(ctx):
    resumes = ctx['resumes']
    jobs = ctx['jobs']
    aliases = ctx['aliases']
    allowed = ctx['allowed']
    st.subheader('Candidate Match Lab')
    st.caption('A requirement-by-requirement evidence review, interview preparation and resume feedback workspace. The existing fit-score formula is unchanged.')
    match_job = st.selectbox('Select target role', jobs, format_func=lambda x: f"{x['job_id']} — {x['title']}", key='match_lab_job')
    st.text_area('Job description used for this review', value=match_job.get('description', ''), height=125, disabled=True, key='match_lab_jd')
    source = st.radio('Candidate source', ['Sample candidate dataset', 'Upload additional resumes'] if allowed('process_resumes') else ['Sample candidate dataset'], horizontal=True, key='match_lab_source')
    if source == 'Sample candidate dataset':
        split_choice = st.selectbox('Candidate pool', ['test', 'validation', 'train', 'all'], key='match_lab_split')
        match_pool = resumes if split_choice == 'all' else [r for r in resumes if r['split'] == split_choice]
    else:
        match_files = st.file_uploader('Upload PDF, DOCX or TXT resumes', type=['pdf', 'docx', 'txt'], accept_multiple_files=True, key='match_lab_files')
        match_pool = []
        for uploaded in match_files or []:
            try:
                content, metadata = extract_text_from_upload(uploaded, return_metadata=True)
                if metadata.get('characters', 0) >= 80:
                    match_pool.append({'resume_id': unique_name(Path(uploaded.name).stem, match_pool), 'text': content, 'extraction_metadata': metadata})
                else:
                    st.warning(f"{uploaded.name}: too little readable text was extracted; check the document or OCR setup.")
            except Exception as exc:
                st.warning(f"Could not read {uploaded.name}: {exc}")
    if match_pool:
        match_engine_choice = st.selectbox(
            'Semantic matching engine',
            ['Auto (Transformer when available)', 'Transparent lexical fallback'],
            key='match_lab_engine',
            help='The transformer model adds meaning-based similarity; the lexical fallback keeps the project fully usable offline.'
        )
        match_mode = 'auto' if match_engine_choice.startswith('Auto') else 'hybrid'
        match_ranked = rank_candidates(match_job, match_pool, aliases, (0.50, 0.30, 0.20), relevance_mode=match_mode)
        st.caption('Text engine: ' + match_ranked[0]['relevance_backend'] if match_ranked else 'No candidates to rank.')
        ranking_frame = pd.DataFrame([{'Rank': i + 1, 'Candidate': item['resume_id'], 'Fit estimate': item['score'], 'Skill coverage': item['skill_coverage_score'], 'Matched skills': ', '.join(item['matched_skills']), 'Not detected': ', '.join(item['missing_skills'])} for i, item in enumerate(match_ranked)])
        st.markdown('### Candidate shortlist overview')
        st.dataframe(ranking_frame, width='stretch', hide_index=True)
        st.download_button('Export match overview CSV', csv_safe(ranking_frame), 'hiresense_v22_match_overview.csv', 'text/csv')
        candidate_id = st.selectbox('Choose candidate for detailed review', [item['resume_id'] for item in match_ranked], key='match_lab_candidate')
        selected = next(item for item in match_ranked if item['resume_id'] == candidate_id)
        original = next(item for item in match_pool if item.get('resume_id') == candidate_id)
        brief = build_candidate_match_brief(match_job, original, aliases)
        st.markdown('### Candidate evidence brief')
        a, b, c = st.columns(3)
        a.metric('Fit estimate', f"{selected['score']:.1f}/100")
        b.metric('Required-skill coverage', f"{selected['skill_coverage_score']:.1f}%")
        c.metric('Explicit experience', f"{brief['experience_years']:g} years")
        st.dataframe(pd.DataFrame(brief['requirements']), width='stretch', hide_index=True)
        st.caption(brief['methodology'])
        left, right = st.columns(2)
        with left:
            st.markdown('### Resume improvement suggestions')
            for tip in brief['resume_suggestions']:
                st.write('• ' + tip)
        with right:
            st.markdown('### Structured interview kit')
            questions = pd.DataFrame(generate_interview_kit(match_job, brief))
            st.dataframe(questions, width='stretch', hide_index=True)
            st.download_button('Download interview kit CSV', csv_safe(questions), 'hiresense_interview_kit.csv', 'text/csv')
        if allowed('manage_candidates'):
            with st.expander('Draft an outreach email'):
                draft = draft_outreach(match_job, selected['matched_skills'], brief['profile']['projects'])
                st.text_area('Edit before sending (the app does not send email)', value=draft, height=260,
                             key=f"mail_{match_job['job_id']}_{candidate_id}")
        with st.expander('Detailed candidate profile evidence'):
            show_profile_insights(brief['profile'])
        st.warning('Use the fit estimate only as a review aid. Verify evidence with the original resume and ask consistent, job-related questions. Do not make an automated hiring decision.')
    else:
        st.info('No candidate resumes are available yet. Choose the sample dataset or upload readable resumes.')
