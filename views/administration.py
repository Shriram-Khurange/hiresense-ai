"""Page: Administration."""
import streamlit as st
import pandas as pd
import auth


def render(ctx):
    audit = ctx['audit']
    st.subheader('Accounts and audit log')
    st.dataframe(pd.DataFrame(auth.list_users()), width='stretch', hide_index=True)
    with st.form('add_user', clear_on_submit=True):
        st.markdown('**Add a user**')
        name = st.text_input('New username')
        password = st.text_input('Temporary password', type='password')
        role = st.selectbox('Role', list(auth.ROLES))
        if st.form_submit_button('Create user'):
            try:
                auth.create_user(name, password, role)
                audit('user_created', f'{name} as {role}')
                st.success('User created. Ask them to change the password.')
            except ValueError as exc:
                st.error(str(exc))
    target = st.selectbox('Edit user', [u['username'] for u in auth.list_users()])
    record = auth.get_user(target)
    with st.form('edit_user'):
        role = st.selectbox('Role', list(auth.ROLES), index=list(auth.ROLES).index(record['role']), key=f'role_{target}')
        active = st.checkbox('Account active', value=bool(record['active']), key=f'active_{target}')
        reset = st.text_input('New password (leave empty to keep)', type='password', key=f'reset_{target}')
        if st.form_submit_button('Save changes'):
            try:
                auth.set_access(target, role, active)
                if reset:
                    auth.set_password(target, reset)
                audit('user_changed', f'{target}: {role}, active={active}, password_reset={bool(reset)}')
                st.success('Saved.')
            except ValueError as exc:
                st.error(str(exc))
    st.markdown('**Recent activity**')
    st.dataframe(pd.DataFrame(auth.read_log()), width='stretch', hide_index=True)
