# DocMind AI
Python 3.11 recommended. 

Run `python -m venv .venv`, activate it, 

then `pip install -r requirements.txt`. 

Copy `.env.example` to `.env` 

and set GROQ_API_KEY, or enter a key in the sidebar. Run `streamlit run app.py`.

Deploy: push this folder to GitHub, create a Streamlit Community Cloud app with app.py as entrypoint, select Python 3.11, and add GROQ_API_KEY in app secrets. Warm up models before presenting. First downloads may be slow; CPU memory limits may require local hosting. Never commit secrets.

*Hybrid search:* normalized MiniLM cosine + BM25, top 20 each, RRF k=60, optional cross encoder over 12 candidates, top 5 evidence chunks. One LLM request per question. Models cached globally, documents kept in session state only. Standalone questions (no conversational query rewriting). Citation validation checks IDs, not factual entailment. No OCR, DOCX tables, or reliable complex PDF table parsing. English-oriented models.

 No guarantee against prompt injection or hallucinations. Latency is measured, not promised. Test with public documents only. Groq receives retrieved excerpts. 

*Demo:* upload sample.txt, index, ask 'What is the deadline for Project Orion?' then 'Who won the 2022 World Cup?' and inspect sources. Switch modes and compare latency. Warm up both models first. 

Run `python -m unittest test_rag` for lightweight tests.
