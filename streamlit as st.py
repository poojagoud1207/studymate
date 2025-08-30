import os
import warnings
import time
import streamlit as st
from PyPDF2 import PdfReader
from langchain.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA,LLMChain
from langchain.embeddings import HuggingFaceInferenceAPIEmbeddings 
from langchain.llms import huggingface_hub
from langchain_google_genai import ChatGoogleGenerativeAI
import chromadb
from langchain.vectorstores import Chroma
from langchain.prompts import PromptTemplate

# Hugging Face API Token (Replace with your token)
HF_TOKEN = "your_huggingface_api_token"
os.environ["HUGGINGFACEHUB_API_TOKEN"] = HF_TOKEN

#Google Gemini API Key
os.environ["GOOGLE_API_KEY"]="your_google_api_key"
st.set_page_config(page_title="StudyMate", layout="wide")

# Sidebar for Data Source Selection
st.sidebar.header("Select Data Source")
data_source = st.sidebar.radio("Choose Input Type", ["URL", "PDF"])

docs = []
url_list = []
retriever = None

if data_source == "URL":
    urls = st.sidebar.text_area("Enter URLs (one per line)", "")
    if urls:
        url_list = [url.strip() for url in urls.split("\n") if url.strip()] 
        try:
            # Attempt to load the URLs
            loader = WebBaseLoader(url_list)
            docs = loader.load() 
        except Exception as e:
            st.sidebar.error("""Invalid URL detected. Please check the URLs and try again.""")

    elif data_source == "PDF":
       # Put this near the top of your script, before line 46
      uploaded_files = st.file_uploader("Upload your files", accept_multiple_files=True)

    if uploaded_files:
     for uploaded_file in uploaded_files:
        st.write(f"Filename: {uploaded_file.name}")

        text = "\n".join([page.extract_text() for page in st.write.pages if page.extract_text()])
        docs.append(text)

if docs:
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=256, chunk_overlap=50)
    # Embeddings & Vector Store
    embeddings = HuggingFaceInferenceAPIEmbeddings(api_key=HF_TOKEN,
                 model_name="sentence-transformers/all-mpnet-base-v2")
    
    if data_source == "URL":        
        chunks = text_splitter.split_documents(docs)
        vectorstore = Chroma.from_documents(chunks, embeddings)
    elif data_source == "PDF":
        chunks = text_splitter.split_text("\n".join(docs))
        vectorstore = Chroma.from_texts(chunks, embeddings)

    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 5})
model = ChatGoogleGenerativeAI(model="gemini-1.5-flash-002")

st.header("StudyMate : AI Chatbot for Student Learning📚")
st.write("""AI-powered chatbot that generates structured study notes from URLs or PDFs.""")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# Display chat history
for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input in the main area
user_input = st.chat_input("Type your message...")
if user_input:
    # Append user message to chat history and display immediately
    st.session_state["messages"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    if retriever:
        with st.spinner("Generating response..."):
            docs_rel = retriever.get_relevant_documents(user_input)
            context = "\n\n".join([doc.page_content for doc in docs_rel])

            prompt = f"""
            You are **StudyMate**, an AI Study Assistant. Answer the user's question based on the extracted study material:
            {context}
            """
            prompt_template = PromptTemplate(template=prompt, input_variables=["question"])
            chain = LLMChain(llm=model, prompt=prompt_template)

            bot_response = chain.run(question=user_input)

            # Append bot response to chat history
            st.session_state["messages"].append({"role": "assistant", "content": bot_response})

            with st.chat_message("assistant"):
                st.markdown(bot_response)
