from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
#load e-book pdf
loader = PyPDFLoader("Artificial Intelligence, Machine Learning, and Deep Learning_book.pdf")
docs = loader.load()

#split into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
chunks = splitter.split_documents(docs)



#Create embedding and vector store
from langchain_community.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

#Create vector Db
vectorstore = Chroma.from_documents(chunks,embedding_model,persist_directory=r"C:\Users\Vedant Shende\PycharmProjects\PythonProject\book summarizer\Artificial Intelligence, Machine Learning, and Deep Learning_book.pdf")


vectorstore.persist()


#Setup Rag Retriver and LLM
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq

llm = ChatGroq(model="llama-3.1-8b-instant")
retriever = vectorstore.as_retriever(search_kwargs={"k":3})
qa_chain =RetrievalQA.from_chain1-type(

    llm=llm,
    retriever=retriever,
    return_source_documents=True
)


#UI For the App
import streamlit as st
st.title("📖 E-Book Tutor")
st.write("Ask me anything about your uploaded  e-book!")
query = st.text_input("Your Question:")

if query:
    response = qa_chain.invoke({"query": query})
    st.write("**Answer:**", response["result"])

    # Show sources (where the answer came from)
    with st.expander("📌 Sources"):
        for doc in response["source_documents"]:
            st.write(doc.page_content[:300] + "...")