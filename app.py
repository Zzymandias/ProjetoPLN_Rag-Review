import os
import streamlit as st

from transformers import pipeline
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


# =========================
# Configuração da página
# =========================
st.set_page_config(
    page_title="RAG Reviews de Produtos",
    page_icon="🛒",
    layout="wide"
)


# =========================
# Funções auxiliares
# =========================
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


@st.cache_resource
def load_vectorstore():
    if not os.path.exists("faiss_reviews"):
        raise FileNotFoundError(
            "Pasta 'faiss_reviews' não encontrada. Execute build_index.py primeiro."
        )

    embeddings = load_embeddings()

    return FAISS.load_local(
        "faiss_reviews",
        embeddings,
        allow_dangerous_deserialization=True
    )


@st.cache_resource
def load_llm():
    pipe = pipeline(
        "text-generation",
        model="Qwen/Qwen2.5-0.5B-Instruct",
        max_new_tokens=256,
        do_sample=False,
        return_full_text=False
    )

    return HuggingFacePipeline(pipeline=pipe)


@st.cache_resource
def load_rag_chain():
    vectorstore = load_vectorstore()
    llm = load_llm()

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    prompt = PromptTemplate(
        template="""
Você é um analista de reviews de produtos.

Responda somente com base no contexto fornecido.
Responda em português de forma objetiva.

Contexto:
{context}

Pergunta:
{question}

Resposta:
""",
        input_variables=["context", "question"]
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain, retriever


# =========================
# Interface
# =========================
st.title("Sistema RAG para Análise de Reviews")
st.markdown("""
Este sistema utiliza **Retrieval-Augmented Generation (RAG)** para responder
perguntas sobre avaliações de produtos com base em reviews reais.
""")


# =========================
# Carregamento do sistema
# =========================
try:
    chain, retriever = load_rag_chain()
except Exception as e:
    st.error(f"Erro ao carregar o sistema: {e}")
    st.stop()


# =========================
# Entrada da pergunta
# =========================
question = st.text_area(
    "Digite sua pergunta:",
    height=120,
    placeholder="Ex.: Quais são os principais problemas relatados pelos clientes?"
)


# =========================
# Botão
# =========================
if st.button("Consultar"):
    if not question.strip():
        st.warning("Digite uma pergunta.")
    else:
        with st.spinner("Consultando a base de reviews..."):
            try:
                response = chain.invoke(question)

                st.subheader("Resposta")
                st.success(response)

                docs = retriever.invoke(question)

                with st.expander("Contexto recuperado"):
                    for i, doc in enumerate(docs, 1):
                        st.markdown(f"**Chunk {i}:**")
                        st.write(doc.page_content[:1500])
                        st.markdown("---")

            except Exception as e:
                st.error(f"Erro durante a consulta: {e}")


# =========================
# Rodapé
# =========================
st.markdown("---")
st.caption("Projeto acadêmico de PLN — Implementação de Sistema RAG com LangChain")