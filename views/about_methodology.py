"""Page: About & Methodology."""
import streamlit as st


def render(ctx):
    st.subheader('Transparent scoring methodology')
    st.markdown('''The balanced configuration combines three interpretable components:
    - **50% hybrid relevance:** 65% literal TF-IDF similarity and 35% transparent phrase-expansion similarity. This provides limited contextual matching; it is not transformer-based semantic understanding.
    - **30% experience score:** `min(candidate years / required years, 1)`.
    - **20% required-skill coverage:** matched required skills divided by all required skills. Extra skills do not reduce coverage.

    `Fit score = 100 × (0.50 × Hybrid relevance + 0.30 × Experience + 0.20 × Required-skill coverage)`

    An optional 10/10/80 configuration is also provided. Its weights were selected using the validation split only. This is a dataset-specific experiment, not a universally optimal formula.''')
    st.markdown('### Advanced profile intelligence (new)')
    st.write('The profile layer extracts project/build evidence, work-history snippets, education, certifications, measurable achievement statements and supporting skill snippets. It is rule-based and evidence-oriented; it does not infer candidate quality or change the numeric fit score. Missing evidence means not detected in the text, not proof that the candidate lacks the capability.')
    st.markdown('### Responsible use')
    st.write('Email/phone strings and clearly labelled or first-line display-name fields are excluded from text similarity. This is not complete PII removal or a validated demographic-bias mitigation system; other sensitive clues may remain in resume text. Do not use this classroom prototype to make real employment decisions. Human review is essential.')
    st.markdown('### v2.2 Candidate Match Lab')
    st.write('The Candidate Match Lab presents requirement-by-requirement resume evidence, structured interview question templates and resume-improvement suggestions. It reuses the existing fit estimate and does not introduce a pretrained semantic model or automated hiring decision.')
    st.markdown('### Recruitment workflow additions')
    st.write('A local SQLite recruiter workspace supports job-opening records, candidate pipeline stages, interview date/time notes, recruiter notes, structured five-criterion interview scorecards and recruitment analytics. Uploaded candidate summaries are stored locally; raw resume files and full resume text are not saved in the database.')
    st.markdown('### Known limitations')
    st.write('Small synthetic dataset; experience extraction is rule-based; Context matching uses a small explicit synonym/phrase dictionary rather than a pretrained language model; no validated real-world hiring outcomes; login and encryption are basic and local only, with no HTTPS or multi-factor sign-in; OCR depends on optional Tesseract installation.')
