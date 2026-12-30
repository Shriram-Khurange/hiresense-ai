import streamlit as st
import os
import time
from hiresense import load_dataset
import recruitment_db as rdb
import auth
from views import (overview, rank_candidates, upload_resumes, talent_pool_insights, candidate_match_lab, recruitment_crm, job_intelligence, resume_parser, model_evaluation, supervised_ml_lab, administration, about_methodology)

st.set_page_config(page_title='HireSense AI',page_icon='🧠',layout='wide')
st.markdown('''<style>
.main{background:#f7f9fc}.block-container{padding-top:1.5rem}
.hero{padding:1.4rem 1.7rem;border-radius:18px;background:linear-gradient(120deg,#14213d,#315b96);color:white;margin-bottom:1rem}
.hero h1{color:white;margin:0}.hero p{color:#e7efff;margin:.35rem 0 0}.stMetric{background:white;border:1px solid #e5eaf2;padding:12px 14px;border-radius:12px}.stTabs [data-baseweb=tab-list]{gap:8px}.stTabs [data-baseweb=tab]{border-radius:8px;padding:8px 14px}.stButton>button{border-radius:9px;font-weight:600}.stDownloadButton>button{border-radius:9px}
</style>''',unsafe_allow_html=True)
resumes,jobs,aliases=load_dataset()
rdb.init_db()
auth.init_auth()


def secret(name):
    """A setting from Streamlit secrets or the environment."""
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except FileNotFoundError:
        pass
    return os.environ.get(name, '')


# A hosted app has no terminal, so the first admin comes from private settings.
if not auth.has_users() and secret('ADMIN_USERNAME') and secret('ADMIN_PASSWORD'):
    try:
        auth.create_user(secret('ADMIN_USERNAME'), secret('ADMIN_PASSWORD'), 'admin')
    except ValueError as exc:
        st.error(f'Admin account was not created: {exc}')
PUBLIC_DEMO = secret('PUBLIC_DEMO').lower() == 'true'
IDLE_SECONDS = 30 * 60

def current_user():
    """Re-read the account on every run, so disabling it takes effect at once."""
    session = st.session_state.get('auth')
    if not session:
        return None
    if session.get('guest') and PUBLIC_DEMO:
        return {'username': 'guest', 'role': 'viewer', 'active': 1, 'guest': True}
    if session.get('guest'):
        st.session_state.clear()
        return None
    user = auth.get_user(session['username'])
    if not user or not user['active'] or user['version'] != session['version'] or time.time() - session['seen'] > IDLE_SECONDS:
        st.session_state.clear()
        return None
    session['seen'] = time.time()
    return user

user = current_user()
if not user:
    st.title('HireSense AI — sign in')
    if PUBLIC_DEMO:
        st.write('Reviewers can look around without an account. Guests can try a resume upload; nothing is saved.')
        if st.button('Explore the demo as a guest', type='primary'):
            st.session_state['auth'] = {'guest': True}
            st.rerun()
    if not auth.has_users():
        st.info('No accounts yet. In a terminal in the project folder, run:  python manage_users.py create-admin yourname')
        st.stop()
    with st.form('login'):
        name = st.text_input('Username')
        password = st.text_input('Password', type='password')
        if st.form_submit_button('Sign in', type='primary'):
            found = auth.authenticate(name, password)
            if found:
                st.session_state['auth'] = {'username': found['username'], 'version': found['version'], 'seen': time.time()}
                st.rerun()
            st.error('Sign-in failed. After 5 wrong passwords an account locks for 15 minutes.')
    st.stop()

def allowed(permission):
    return auth.can(user, permission)

def audit(action, target=''):
    auth.log(user['username'], action, target)
# Keep the supplied demonstration jobs available while allowing locally-created jobs.
for _job in jobs:
    rdb.save_job(_job['job_id'], _job['title'], _job.get('description',''),
                 _job.get('required_skills',''), _job.get('minimum_years',0))
def get_all_jobs():
    return rdb.list_jobs()
jobs = get_all_jobs()

st.markdown('<div class="hero"><h1>🧠 HireSense AI</h1><p>Resume intelligence · Explainable ranking · Recruiter workflow <span style="opacity:.8">| v2.9 · Supervised Ranking Lab</span></p></div>',unsafe_allow_html=True)
with st.sidebar:
    st.title('Navigation')
    pages = ['Overview','Rank Candidates','Upload Resumes','Talent Pool Insights','Candidate Match Lab','Recruitment CRM','Job Intelligence','Resume Parser','Model Evaluation','Supervised ML Lab','About & Methodology','Administration']
    needs = {'Upload Resumes': 'process_resumes', 'Recruitment CRM': 'manage_candidates', 'Administration': 'manage_users'}
    def can_open(p):
        # Guests may try the upload page; that page saves nothing for them.
        return allowed(needs.get(p, 'view')) or (p == 'Upload Resumes' and bool(user.get('guest')))
    page=st.radio('Choose workspace', [p for p in pages if can_open(p)])
    st.caption(f"Signed in as {user['username']} ({user['role']})")
    if st.button('Sign out'):
        audit('logout')
        st.session_state.clear()
        st.rerun()
    if not user.get('guest'):
        with st.expander('Change my password'):
            with st.form('own_password', clear_on_submit=True):
                old = st.text_input('Current password', type='password')
                new = st.text_input('New password', type='password')
                if st.form_submit_button('Change'):
                    if not auth.authenticate(user['username'], old):
                        st.error('Current password is wrong.')
                    else:
                        try:
                            auth.set_password(user['username'], new)
                            audit('password_changed')
                            st.session_state.clear()
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))
    st.caption('Educational prototype • Synthetic dataset')

if not can_open(page):  # second check behind the menu filter
    st.error('You do not have access to this page.')
    st.stop()

VIEWS = {
    'Overview': overview,
    'Rank Candidates': rank_candidates,
    'Upload Resumes': upload_resumes,
    'Talent Pool Insights': talent_pool_insights,
    'Candidate Match Lab': candidate_match_lab,
    'Recruitment CRM': recruitment_crm,
    'Job Intelligence': job_intelligence,
    'Resume Parser': resume_parser,
    'Model Evaluation': model_evaluation,
    'Supervised ML Lab': supervised_ml_lab,
    'Administration': administration,
    'About & Methodology': about_methodology,
}
VIEWS[page].render({'resumes': resumes, 'jobs': jobs, 'aliases': aliases,
                    'get_all_jobs': get_all_jobs, 'allowed': allowed, 'audit': audit,
                    'guest': bool(user.get('guest'))})
