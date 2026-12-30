"""Page: Resume Parser."""
import streamlit as st
from hiresense import parse_resume


def render(ctx):
    resumes = ctx['resumes']
    aliases = ctx['aliases']
    st.subheader('Inspect extracted resume information')
    mode=st.radio('Input method',['Use sample resume','Paste resume text'],horizontal=True)
    if mode=='Use sample resume':
        selected=st.selectbox('Sample candidate',resumes,format_func=lambda x:x['resume_id'])
        text=selected['text']
    else: text=st.text_area('Paste resume text',height=220,placeholder='Relevant experience: 3 years\nSkills: Python, SQL...')
    if st.button('Parse resume',type='primary'):
        if not text.strip(): st.warning('Please provide resume text.')
        else:
            p=parse_resume(text,aliases)
            c1,c2=st.columns(2); c1.metric('Experience',f"{p['years_experience']:g} years"); c2.metric('Detected skills',len(p['skills']))
            st.write('**Canonical skills**'); st.write(', '.join(p['skills']) or 'No supported skills detected')
            st.write('**Contact extraction (not used for ranking)**'); st.json({'email':p['email'],'phone':p['phone']})
