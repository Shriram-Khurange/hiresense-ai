"""Page: Recruitment CRM."""
import streamlit as st
import pandas as pd
import plotly.express as px
import json
import recruitment_db as rdb
from security import csv_safe
from security import md_safe
from hiresense import load_dataset

from hiresense import decision_agreement


def render(ctx):
    get_all_jobs = ctx['get_all_jobs']
    allowed = ctx['allowed']
    audit = ctx['audit']
    st.subheader('Recruitment operations workspace')
    st.caption('Create job openings, manage candidate stages and record interview feedback. Data is stored locally on this computer.')
    tab_jobs, tab_pipeline, tab_analytics = st.tabs(['Job openings', 'Candidate pipeline', 'Recruitment analytics'])
    with tab_jobs:
        st.markdown('### Create a job opening')
        with st.form('create_job_form', clear_on_submit=True):
            left, right = st.columns(2)
            with left:
                new_id = st.text_input('Job ID', placeholder='e.g. DS-2026-01')
                new_title = st.text_input('Job title', placeholder='e.g. Junior Data Analyst')
                min_years = st.number_input('Minimum experience (years)', min_value=0.0, max_value=50.0, value=0.0, step=0.5)
            with right:
                skills = st.text_input('Required skills (comma-separated)', placeholder='Python, SQL, Excel')
                description = st.text_area('Job description', height=115)
            submitted = st.form_submit_button('Save job opening', type='primary')
            if submitted:
                if not new_id.strip() or not new_title.strip():
                    st.error('Job ID and job title are required.')
                elif any(x['job_id'].lower() == new_id.strip().lower() for x in get_all_jobs()):
                    st.error('That Job ID already exists. Choose a unique ID.')
                else:
                    normalized_skills = '|'.join(dict.fromkeys(x.strip().lower() for x in skills.split(',') if x.strip()))
                    rdb.save_job(new_id, new_title, description, normalized_skills, min_years)
                    audit('job_created', new_id.strip())
                    st.success('Job opening saved.')
                    st.rerun()
        st.markdown('### Current job openings')
        job_rows = get_all_jobs()
        if job_rows:
            st.dataframe(pd.DataFrame([{
                'Job ID': j['job_id'], 'Title': j['title'],
                'Required skills': j['required_skills'].replace('|', ', '),
                'Minimum experience': j['minimum_years']
            } for j in job_rows]), width='stretch', hide_index=True)
            custom_ids = [j['job_id'] for j in job_rows if j['job_id'] not in {x['job_id'] for x in load_dataset()[1]}]
            if custom_ids and allowed('delete_data'):
                delete_id = st.selectbox('Delete a custom job opening', custom_ids)
                if st.button('Delete selected job', type='secondary'):
                    rdb.delete_job(delete_id)
                    audit('job_deleted', delete_id)
                    st.success('Job and its tracked candidate records were deleted.')
                    st.rerun()
    with tab_pipeline:
        st.markdown('### Candidate pipeline')
        all_jobs = get_all_jobs()
        job_filter = st.selectbox('Filter by job', ['All jobs'] + [f"{j['job_id']} — {j['title']}" for j in all_jobs])
        selected_job_id = None if job_filter == 'All jobs' else job_filter.split(' — ', 1)[0]
        records = rdb.list_candidates(selected_job_id)
        if not records:
            st.info('No uploaded candidates are tracked yet. Use Upload Resumes to parse and rank resumes; their summaries will appear here.')
        else:
            stage_counts = pd.DataFrame(records).groupby('status').size().reset_index(name='Candidates')
            st.plotly_chart(px.bar(stage_counts, x='status', y='Candidates', title='Pipeline overview'), width='stretch')
            st.dataframe(pd.DataFrame([{
                'Candidate': c['display_name'], 'Job': c['job_title'], 'Fit score': c['fit_score'],
                'Stage': c['status'], 'Experience': c['experience_years'],
                'Interview score (/5)': c.get('scorecard_score', 0),
                'Matched skills': c['matched_skills'], 'Missing skills': c['missing_skills']
            } for c in records]), width='stretch', hide_index=True)
            candidate_options = {f"{c['display_name']} | {c['job_id']} | record {c['id']}": c for c in records}
            chosen_label = st.selectbox('Select candidate to update', list(candidate_options))
            chosen = candidate_options[chosen_label]
            with st.form('update_candidate_form'):
                status_options = ['New', 'Screening', 'Shortlisted', 'Interview', 'Offer', 'Hired', 'Rejected', 'On Hold']
                status = st.selectbox('Pipeline stage', status_options, index=status_options.index(chosen['status']) if chosen['status'] in status_options else 0)
                interview_at = st.text_input('Interview date/time', value=chosen.get('interview_at',''), placeholder='YYYY-MM-DD HH:MM')
                notes = st.text_area('Recruiter notes', value=chosen.get('notes',''))
                feedback = st.text_area('Interviewer feedback', value=chosen.get('interviewer_feedback',''))
                update = st.form_submit_button('Update candidate record', type='primary')
                if update:
                    rdb.update_candidate(chosen['id'], status, notes, interview_at, feedback)
                    audit('candidate_updated', chosen['id'])
                    st.success('Candidate record updated.')
                    st.rerun()
            st.markdown('### Structured interview scorecard')
            st.caption('Rate observable, job-related evidence only: 1 = limited evidence, 3 = meets expectations, 5 = strong evidence. This supports consistent human review; it does not make the hiring decision.')
            scorecard_criteria = [
                ('role_knowledge', 'Role knowledge'),
                ('problem_solving', 'Problem solving'),
                ('communication', 'Communication'),
                ('job_related_skills', 'Job-related skills'),
                ('learning_adaptability', 'Learning and adaptability'),
            ]
            try:
                previous_ratings = json.loads(chosen.get('scorecard_json') or '{}')
            except (TypeError, ValueError):
                previous_ratings = {}
            with st.form('interview_scorecard_form'):
                score_cols = st.columns(5)
                ratings = {}
                for idx, (key, label) in enumerate(scorecard_criteria):
                    with score_cols[idx]:
                        ratings[key] = st.select_slider(
                            label, options=[1, 2, 3, 4, 5],
                            value=int(previous_ratings.get(key, 3)),
                            key=f"score_{chosen['id']}_{key}"
                        )
                scorecard_notes = st.text_area(
                    'Evidence notes (include interview examples)',
                    value=chosen.get('scorecard_notes', ''),
                    key=f"scorecard_notes_{chosen['id']}"
                )
                save_scorecard_clicked = st.form_submit_button('Save interview scorecard', type='primary')
                if save_scorecard_clicked:
                    avg_score = rdb.save_scorecard(chosen['id'], ratings, scorecard_notes)
                    audit('scorecard_saved', chosen['id'])
                    st.success(f'Interview scorecard saved. Average evidence rating: {avg_score:.2f}/5')
                    st.rerun()
            if previous_ratings:
                st.write('**Saved criterion ratings**')
                st.dataframe(
                    pd.DataFrame([{'Criterion': k.replace('_', ' ').title(), 'Rating (/5)': v} for k, v in previous_ratings.items()]),
                    width='stretch', hide_index=True
                )
            if allowed('delete_data'):
                with st.expander('Delete this candidate record'):
                    sure = st.checkbox(f"Permanently delete {md_safe(chosen['display_name'])}", key=f"sure_{chosen['id']}")
                    if st.button('Delete candidate', disabled=not sure):
                        rdb.delete_candidate(chosen['id'])
                        audit('candidate_deleted', chosen['id'])
                        st.rerun()
            export_df = pd.DataFrame(records)
            st.download_button('Export candidate pipeline CSV', csv_safe(export_df), 'hiresense_candidate_pipeline.csv', 'text/csv')
    with tab_analytics:
        st.markdown('### Recruitment analytics')
        analytics_records = rdb.list_candidates()
        if not analytics_records:
            st.info('Analytics will appear after you upload resumes and track candidates.')
        else:
            analytics_df = pd.DataFrame(analytics_records)
            total_candidates = len(analytics_df)
            shortlisted = int(analytics_df['status'].isin(['Shortlisted', 'Interview', 'Offer', 'Hired']).sum())
            hired = int((analytics_df['status'] == 'Hired').sum())
            avg_fit = float(analytics_df['fit_score'].mean())
            k1, k2, k3, k4 = st.columns(4)
            k1.metric('Tracked candidates', total_candidates)
            k2.metric('Advanced to shortlist+', shortlisted, f'{shortlisted / total_candidates:.0%} of tracked')
            k3.metric('Hired', hired)
            k4.metric('Average fit estimate', f'{avg_fit:.1f}/100')
            check = decision_agreement(analytics_records)
            st.markdown('**Do recruiter decisions agree with the scores?**')
            if check['pairs'] < 20:
                st.caption(f"Needs at least 20 advanced-versus-rejected pairs for the same job; {check['pairs']} so far.")
            else:
                st.metric('Advanced candidate scored higher than rejected one', f"{check['agreement']:.0%}")
                st.caption('50% is no better than chance. A falling figure is a reason to review the scoring by hand; nothing retrains automatically.')
            stage_order = ['New', 'Screening', 'Shortlisted', 'Interview', 'Offer', 'Hired', 'Rejected', 'On Hold']
            stage_frame = analytics_df['status'].value_counts().reindex(stage_order, fill_value=0).rename_axis('Stage').reset_index(name='Candidates')
            left, right = st.columns(2)
            with left:
                st.plotly_chart(px.bar(stage_frame, x='Stage', y='Candidates', title='Candidate pipeline by stage'), width='stretch')
            with right:
                score_df = analytics_df[analytics_df['scorecard_score'] > 0]
                if not score_df.empty:
                    st.plotly_chart(px.histogram(score_df, x='scorecard_score', nbins=5, title='Interview evidence score distribution'), width='stretch')
                else:
                    st.info('Save interview scorecards to view interview score distribution.')
            st.caption('These are operational summaries of the records in this local database, not validated hiring-performance metrics. Fit estimates and interview ratings must be reviewed by people.')
            st.download_button('Export recruitment analytics CSV', csv_safe(analytics_df), 'hiresense_recruitment_analytics.csv', 'text/csv')
    st.warning('Prototype limitation: sign-in and note encryption are basic; there is no HTTPS, multi-factor sign-in, email delivery or calendar integration. Use fictional/test data only; do not upload real applicant personal information to an unsecured demo.')
