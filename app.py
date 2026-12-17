import os,time,hashlib
import streamlit as st
from dotenv import load_dotenv
from rag import Index,chunks,messages,validate
load_dotenv(); st.set_page_config(page_title='DocMind AI',page_icon='📚',layout='wide')
@st.cache_resource
def encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu')
@st.cache_resource
def reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder('cross-encoder/ms-marco-MiniLM-L6-v2',device='cpu',max_length=512)
def secret(k,default=''):
    try: return os.getenv(k) or st.secrets.get(k,default)
    except Exception: return os.getenv(k,default)
st.title('DocMind AI'); st.caption('Document intelligence • Hybrid search • Evidence-first answers')
with st.sidebar:
    st.header('Knowledge base')
    files=st.file_uploader('Upload documents',type=['pdf','docx','txt'],accept_multiple_files=True)
    mode=st.radio('Retrieval mode',['Fast · Hybrid','Precision · Hybrid + reranker'])
    key=secret('GROQ_API_KEY') or st.text_input('Groq API key',type='password')
    model=st.text_input('Groq model',secret('GROQ_MODEL','llama-3.3-70b-versatile'))
    st.caption('Only retrieved excerpts and your question are sent to Groq. Do not upload confidential documents.')
    if st.button('Warm up models'):
        with st.spinner('Loading models…'):
            encoder().encode(['warmup']);
            if mode.startswith('Precision'): reranker().predict([('warmup','warmup')])
        st.success('Models ready')
    if st.button('Clear session'):
        for k in ['index','signature','history']: st.session_state.pop(k,None)
        st.rerun()
if not files: st.session_state.pop('index',None); st.session_state.pop('signature',None); st.session_state.pop('history',None); st.info('Upload a text-based PDF, DOCX or TXT to begin.'); st.stop()
sig=tuple((f.name,hashlib.sha256(f.getvalue()).hexdigest()) for f in files)
if sig!=st.session_state.get('signature'):
    for k in ['index','signature','history']: st.session_state.pop(k,None)
    if not st.button('Index documents',type='primary'): st.stop()
    try:
        if sum(f.size for f in files)>25*1024*1024: raise ValueError('Combined upload limit is 25 MB.')
        with st.spinner('Extracting and embedding documents…'):
            start=time.perf_counter(); rows=[]
            for f in files:
                part=chunks(f.name,f.getvalue())
                if not part: st.warning(f'{f.name}: no extractable text; scanned files require OCR.')
                rows.extend(part)
            if not rows: raise ValueError('No extractable text.')
            if len(rows)>5000: raise ValueError('Limit: 5,000 chunks per session.')
            st.session_state.index=Index(rows,encoder()); st.session_state.signature=sig; st.session_state.history=[]
            st.session_state.ingestion=time.perf_counter()-start
    except Exception as e: st.error(f'Indexing failed: {e}'); st.stop()
idx=st.session_state.index
c1,c2,c3=st.columns(3); c1.metric('Documents',len(files)); c2.metric('Chunks',len(idx.rows)); c3.metric('Indexing',f'{st.session_state.ingestion:.2f}s')
def render(item):
    st.markdown(item['answer'])
    st.caption(f"Retrieval {item['retrieval']:.3f}s | Reranking {item['rerank']:.3f}s | Generation {item['generation']:.2f}s | Total {item['total']:.2f}s")
    for r in item['cited']:
        with st.expander(f"[{r['id']}] {r['source']} · {r['location']}"): st.text(r['text'])
    with st.expander('Inspect all retrieved chunks'):
        for r in item['rows']:
            st.caption(f"[{r['id']}] {r['source']} · {r['location']} · cosine {r['similarity']:.3f}"); st.text(r['text'])
for item in st.session_state.history:
    with st.chat_message('user'): st.write(item['q'])
    with st.chat_message('assistant'): render(item)
if q:=st.chat_input('Ask a standalone question about your documents',max_chars=2000):
    if not key: st.error('Enter a Groq API key in the sidebar.'); st.stop()
    with st.chat_message('user'): st.write(q)
    with st.chat_message('assistant'):
        try:
            from groq import Groq
            start=time.perf_counter()
            with st.spinner('Retrieving evidence…'):
                rows,rt,rr=idx.search(q,reranker() if mode.startswith('Precision') else None)
            gen=time.perf_counter()
            with st.spinner('Generating and checking citations…'):
                response=Groq(api_key=key,timeout=25,max_retries=0).chat.completions.create(model=model,messages=messages(q,rows),temperature=0,max_completion_tokens=500)
                answer,cited=validate(response.choices[0].message.content or '',rows)
            item=dict(q=q,answer=answer,cited=cited,rows=rows,retrieval=rt,rerank=rr,generation=time.perf_counter()-gen,total=time.perf_counter()-start)
            st.session_state.history.append(item); render(item)
        except Exception as e: st.error(f'Request failed ({type(e).__name__}). Check model availability, API key, network or rate limits; retry when ready.')
