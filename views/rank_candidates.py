"""Page: Rank Candidates."""
import streamlit as st
import pandas as pd
from security import csv_safe
from hiresense import rank_candidates
from hiresense import similar_candidates
from views.common import show_profile_insights


def render(ctx):
    resumes = ctx['resumes']
    jobs = ctx['jobs']
    aliases = ctx['aliases']
    st.subheader('Job-specific candidate ranking')
    job=st.selectbox('Select job role',jobs,format_func=lambda x:f"{x['job_id']} — {x['title']}")
    split=st.selectbox('Candidate pool',['train','validation','test'],index=2)
    pool=[r for r in resumes if r['split']==split]
    model_choice=st.radio('Scoring configuration',['Balanced (50/30/20)','Validation experiment (10/10/80)'],horizontal=True)
    weights=(0.50,0.30,0.20) if model_choice.startswith('Balanced') else (0.10,0.10,0.80)
    relevance_choice = st.selectbox(
        'Text intelligence engine',
        ['Auto (Transformer when available)', 'Transparent lexical fallback'],
        help='Transformer mode uses Sentence Transformers when installed; otherwise the app safely falls back to its existing lexical/contextual engine.'
    )
    relevance_mode = 'auto' if relevance_choice.startswith('Auto') else 'hybrid'
    partial = st.checkbox('Give partial credit (70%) for related skills, e.g. React for Vue')
    infer = st.checkbox('Count inferred skills, e.g. PyTorch implies Python')
    ranked=rank_candidates(job,pool,aliases,weights,relevance_mode=relevance_mode,related_credit=0.7 if partial else 0.0, count_inferred=infer)
    st.caption('Text engine: ' + ranked[0]['relevance_backend'] if ranked else 'No candidates in this pool.')
    st.caption(f"Ranking {len(pool)} candidates for {job['title']}. Scores are decision-support estimates, not hiring decisions.")
    df=pd.DataFrame([{'Rank':i+1,'Candidate':x['resume_id'],'Fit score':x['score'],'Skills':', '.join(x['matched_skills']),'Experience':f"{x['years_experience']:g} yrs"} for i,x in enumerate(ranked)])
    st.dataframe(df,width='stretch',hide_index=True)
    st.markdown('### Side-by-side candidate comparison')
    compare_ids = st.multiselect(
        'Choose candidates to compare',
        options=[x['resume_id'] for x in ranked],
        default=[x['resume_id'] for x in ranked[:min(3, len(ranked))]],
        key='candidate_compare_ids'
    )
    if compare_ids:
        selected = [x for x in ranked if x['resume_id'] in compare_ids]
        comparison = pd.DataFrame([{
            'Candidate': x['resume_id'],
            'Fit score': x['score'],
            'Text relevance': x['text_relevance_score'],
            'Experience score': x['experience_score'],
            'Skill coverage': x['skill_coverage_score'],
            'Matched skills': ', '.join(x['matched_skills']),
            'Missing skills': ', '.join(x['missing_skills']),
            'Projects detected': len(x.get('profile_analysis', {}).get('projects', [])),
            'Achievements detected': len(x.get('profile_analysis', {}).get('achievement_evidence', [])),
            'Evidence completeness': x.get('profile_analysis', {}).get('evidence_completeness_score', 0),
        } for x in selected])
        st.dataframe(comparison, width='stretch', hide_index=True)
        st.download_button('Download comparison CSV', csv_safe(comparison), 'candidate_comparison.csv', 'text/csv')
    st.markdown('### Find similar candidates')
    like = st.selectbox('Show resumes similar to', [x['resume_id'] for x in ranked], key='similar_to')
    st.caption('Similarity compares wording across all sample resumes. It is not a judgement of quality.')
    st.dataframe(pd.DataFrame(similar_candidates(like, resumes)), width='stretch', hide_index=True)
    st.markdown('### Candidate explanations')
    for x in ranked[:5]:
        with st.expander(f"#{ranked.index(x)+1} {x['resume_id']} — {x['score']:.2f}/100"):
            a,b,c=st.columns(3); a.metric('Contextual relevance',f"{x['text_relevance_score']:.1f}%"); b.metric('Experience',f"{x['experience_score']:.1f}%"); c.metric('Required-skill coverage',f"{x['skill_coverage_score']:.1f}%")
            st.write(x['explanation'])
            if x['inferred_skills']:
                st.write('**Likely also knows (not written):** ' + ', '.join(f"{s} (from {src})" for s, src in x['inferred_skills'].items()))
            if x['skill_years']:
                st.write('**Stated years per skill:** ' + ', '.join(f"{s}: {y:g}" for s, y in x['skill_years'].items()))
            st.markdown('**How this score is built**')
            st.dataframe(pd.DataFrame([{'Part': n, 'Component (0-100)': v, 'Weight': w, 'Points': round(v * w, 2)} for n, v, w in zip(
                ['Text relevance', 'Experience', 'Required-skill coverage'],
                [x['text_relevance_score'], x['experience_score'], x['skill_coverage_score']], weights)]), width='stretch', hide_index=True)
            show_profile_insights(x.get('profile_analysis', {}))
    st.download_button('Download ranking CSV',csv_safe(pd.DataFrame(ranked)),'candidate_ranking.csv','text/csv')
