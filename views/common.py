"""Helpers shared by several pages."""
import pandas as pd
import streamlit as st

from security import md_safe


def unique_name(stem, existing):
    """Keep same-named files in one upload apart: resume, resume (2), ..."""
    taken = {r['resume_id'] for r in existing}
    name, n = stem, 2
    while name in taken:
        name, n = f'{stem} ({n})', n + 1
    return name

def show_profile_insights(profile):
    """Render evidence-backed profile signals; never present heuristics as facts."""
    q1, q2, q3 = st.columns(3)
    q1.metric('Evidence completeness', f"{profile.get('evidence_completeness_score', 0):.0f}%")
    q2.metric('Extraction confidence', profile.get('extraction_confidence', 'Unknown'))
    q3.metric('Words detected', profile.get('word_count_estimate', 0))
    st.caption('Document diagnostics only — not a measure of candidate ability or suitability.')
    st.markdown('**Project / practical work evidence**')
    if profile.get('projects'):
        for item in profile['projects']:
            st.write('• ' + md_safe(item))
    else:
        st.caption('No clear project evidence was detected. This may reflect resume formatting, not lack of ability.')
    st.markdown('**Measurable achievement evidence**')
    if profile.get('achievement_evidence'):
        for item in profile['achievement_evidence']:
            st.write('• ' + md_safe(item))
    else:
        st.caption('No explicit outcome or metric statement detected.')
    left, right = st.columns(2)
    with left:
        st.markdown('**Potential strengths**')
        for item in profile.get('profile_strengths', []): st.write('✓ ' + item)
        if not profile.get('profile_strengths'): st.caption('No automatic strengths flagged.')
    with right:
        st.markdown('**Items to review**')
        for item in profile.get('profile_gaps', []): st.write('• ' + item)
        if not profile.get('profile_gaps'): st.caption('No profile gaps flagged by these checks.')
    with st.expander('Education, certifications and skill evidence'):
        for label, key in [('Education', 'education_evidence'), ('Certifications', 'certification_evidence'), ('Work experience', 'experience_evidence')]:
            st.markdown(f'**{label}**')
            vals=profile.get(key, [])
            st.write('\n'.join('• '+md_safe(v) for v in vals) if vals else 'Not clearly detected')
        st.markdown('**Skill evidence snippets**')
        evidence=profile.get('skill_evidence', {})
        st.dataframe(pd.DataFrame([{'Skill':k,'Resume evidence':v} for k,v in evidence.items()]), width='stretch', hide_index=True) if evidence else st.caption('No skill snippets available.')
    st.caption(profile.get('analysis_method', 'Heuristic analysis'))
