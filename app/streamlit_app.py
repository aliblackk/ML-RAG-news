import streamlit as st
import requests
from typing import List

API_BASE = 'http://localhost:8000'

st.set_page_config(page_title='RAG Chat (Streamlit)', layout='wide')
st.title('RAG Chat — Streamlit frontend')

if 'messages' not in st.session_state:
    st.session_state['messages'] = []

with st.sidebar.expander('Ingest documents'):
    uploaded = st.file_uploader('Upload text files', accept_multiple_files=True, type=['txt','md'])
    if st.button('Ingest'):
        if not uploaded:
            st.warning('Please choose one or more text files to ingest')
        else:
            files = {}
            for i, f in enumerate(uploaded):
                files[f'name_{i}'] = (f.name, f.getvalue(), 'text/plain')
            try:
                resp = requests.post(f"{API_BASE}/api/ingest", files=files)
                resp.raise_for_status()
                data = resp.json()
                st.success(f"Ingested: {data.get('ingested')}")
            except Exception as e:
                st.error(f"Ingest failed: {e}")

st.markdown('---')

with st.form('query_form'):
    query = st.text_area('Ask a question about the ingested documents', height=120)
    top_k = st.number_input('Number of context docs (top_k)', value=4, min_value=1, max_value=10)
    submitted = st.form_submit_button('Ask')

if submitted and query:
    st.session_state.messages.append({'role': 'user', 'content': query})
    placeholder = st.empty()
    try:
        payload = {'question': query, 'top_k': int(top_k)}
        with placeholder.container():
            st.info('Sending request to API...')
        resp = requests.post(f"{API_BASE}/api/ask", json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        answer = data.get('answer') or data.get('error') or 'No answer'
        sources = data.get('sources', [])
        st.session_state.messages.append({'role': 'assistant', 'content': answer, 'sources': sources})
    except Exception as e:
        st.session_state.messages.append({'role': 'assistant', 'content': f'Error: {e}'})
    finally:
        placeholder.empty()

for msg in st.session_state.messages:
    if msg['role'] == 'user':
        st.markdown(f"**You:** {msg['content']}")
    else:
        st.markdown(f"**Assistant:** {msg['content']}")
        if 'sources' in msg and msg['sources']:
            st.markdown('**Sources:** ' + ', '.join(msg['sources']))

st.markdown('---')
st.caption('Backend API: POST /api/ingest (multipart files), POST /api/ask {query, top_k}')