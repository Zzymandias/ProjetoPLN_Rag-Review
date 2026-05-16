import pandas as pd

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


print("Carregando CSV...")
df = pd.read_csv("B2W-Reviews01.csv", low_memory=False, nrows=1000)

df = df.dropna(subset=["review_text"])


def criar_documento(row):
    return f"""
Produto: {row['product_name']}
Categoria: {row['site_category_lv1']}
Marca: {row['product_brand']}
Nota: {row['overall_rating']}
Recomenda: {row['recommend_to_a_friend']}
Título: {row['review_title']}
Avaliação: {row['review_text']}
"""


print("Criando documentos...")
df["documento"] = df.apply(criar_documento, axis=1)

docs = [
    Document(
        page_content=row["documento"],
        metadata={
            "product_name": row.get("product_name", ""),
            "brand": row.get("product_brand", ""),
            "rating": row.get("overall_rating", ""),
        },
    )
    for _, row in df.iterrows()
]

print("Realizando chunking...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)
chunks = splitter.split_documents(docs)

print("Gerando embeddings...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Criando índice FAISS...")
vectorstore = FAISS.from_documents(chunks, embeddings)
vectorstore.save_local("faiss_reviews")

print(f"Índice criado com sucesso! Total de chunks: {len(chunks)}")