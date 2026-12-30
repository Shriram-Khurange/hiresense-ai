"""Page: Upload Resumes."""
import streamlit as st
import pandas as pd
from pathlib import Path
import recruitment_db as rdb
from security import csv_safe
from hiresense import rank_candidates
from hiresense import extract_text_from_upload
from views.common import show_profile_insights
from views.common import unique_name


def render(ctx):
    jobs = ctx['jobs']
    aliases = ctx['aliases']
    audit = ctx['audit']
    st.subheader('Upload and rank new resumes')
    guest=ctx.get('guest', False)
    if guest:
        st.info('Guest trial: up to 3 files. Results are shown to you only and are not saved. This is a public demo, so use a made-up resume, not a real one.')
    job=st.selectbox('Choose target job',jobs,format_func=lambda x:f"{x['job_id']} — {x['title']}",key='upload_job')
    files=st.file_uploader('Upload resumes (PDF, DOCX or TXT)',type=['pdf','docx','txt'],accept_multiple_files=True)
    if guest and files and len(files) > 3:
        st.warning('Guests can check 3 files at a time. Only the first 3 are used.')
        files=files[:3]
    if files:
        parsed=[]
        extraction_issues=[]
        extraction_rows=[]
        for f in files:
            try:
                content, extraction = extract_text_from_upload(f, return_metadata=True)
                extraction_rows.append({
                    'File': f.name,
                    'Characters extracted': extraction['characters'],
                    'Extraction': extraction['method'],
                    'Pages': extraction.get('pages', 1),
                    'Status': extraction['status'],
                })
                # Do not assign a misleading low fit score to a file from which
                # almost no readable resume text could be extracted.
                if extraction['characters'] < 80:
                    extraction_issues.append({
                        'File': f.name,
                        'Issue': extraction.get('message') or 'Very little readable text was extracted.',
                    })
                    continue
                parsed.append({
                    'resume_id':unique_name(Path(f.name).stem, parsed),
                    'text':content,
                    'extraction_metadata': extraction,
                })
            except Exception as e:
                extraction_issues.append({'File': f.name, 'Issue': str(e)})
        if extraction_rows:
            with st.expander('Resume extraction diagnostics', expanded=bool(extraction_issues)):
                st.dataframe(pd.DataFrame(extraction_rows), width='stretch', hide_index=True)
        if extraction_issues:
            st.warning(f'{len(extraction_issues)} resume(s) were not ranked because readable text could not be extracted. This prevents false zero scores caused by parsing failures.')
            st.dataframe(pd.DataFrame(extraction_issues), width='stretch', hide_index=True)
        if parsed:
            ranked=rank_candidates(job,parsed,aliases,(0.50,0.30,0.20))
            st.success(f'Ranked {len(ranked)} readable resume(s).')
            # Persist a lightweight summary only; original resume text is not written to the database.
            texts = {p['resume_id']: p['text'] for p in parsed}
            for _r in ([] if guest else ranked):
                rdb.save_candidate(
                    candidate_key=rdb.candidate_key_for(_r['resume_id'], texts[_r['resume_id']]), display_name=_r['resume_id'], job_id=job['job_id'],
                    fit_score=_r['score'], matched_skills=', '.join(_r['matched_skills']),
                    missing_skills=', '.join(_r['missing_skills']), experience_years=_r['years_experience']
                )
            batch = (job['job_id'], tuple(sorted(texts)))
            if not guest and st.session_state.get('logged_batch') != batch:
                st.session_state['logged_batch'] = batch
                audit('resumes_processed', f"{len(ranked)} for {job['job_id']}")
            st.caption('Nothing from this guest upload was saved.' if guest else 'Candidate summaries have been saved to the local recruitment tracker. Uploaded resume files and full resume text are not stored in the database.')
            st.caption('Fit scores are estimates based on extracted text. Check the extraction diagnostics and review each resume before making decisions.')
            st.dataframe(pd.DataFrame([{'Rank':i+1,'File':r['resume_id'],'Fit score':r['score'],'Context relevance':r['text_relevance_score'],'Skill coverage':r['skill_coverage_score'],'Project evidence':r['project_evidence_count'],'Achievement evidence':r['achievement_evidence_count'],'Matched skills':', '.join(r['matched_skills']),'Missing skills':', '.join(r['missing_skills']),'Experience (years)':r['years_experience']} for i,r in enumerate(ranked)]),width='stretch',hide_index=True)
            for r in ranked:
                with st.expander(f"{r['resume_id']} — {r['score']:.2f}/100"):
                    st.write(r['explanation'])
                    show_profile_insights(r.get('profile_analysis', {}))
                    st.write('**Detected skills:**', ', '.join(r['all_skills']) or 'None detected')
                    st.write('**Extraction quality:**', r.get('extraction_metadata', {}).get('status', 'Not available'))
            st.download_button('Export uploaded-resume ranking',csv_safe(pd.DataFrame(ranked)),'uploaded_resume_ranking.csv','text/csv')
        elif files:
            st.error('No resumes could be ranked. Check whether the PDFs are scanned images and whether Tesseract OCR is installed, or upload text-based PDF/DOCX/TXT files.')
    else: st.info('Upload one or more resumes to start parsing and ranking.')
