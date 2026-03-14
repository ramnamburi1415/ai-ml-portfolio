"""
rag_engine.py
LangChain RAG pipeline: PDF ingestion → chunking → embedding → ChromaDB → Q&A
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()

CHROMA_DIR = "chroma_db"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

CUSTOM_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful assistant that answers questions based strictly on the
provided document context. If the answer is not in the context, say
"I couldn't find that information in the uploaded document."

Context:
{context}

Question: {question}

Answer:""",
)


class RAGEngine:
    """Retrieval-Augmented Generation engine backed by ChromaDB."""

    def __init__(self, model_name: str = "gpt-4o-mini", temperature: float = 0.0) -> None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not set. Copy .env.example → .env and add your key.")

        self.llm = ChatOpenAI(model=model_name, temperature=temperature, api_key=api_key)
        self.embeddings = OpenAIEmbeddings(api_key=api_key)
        self.vectorstore: Chroma | None = None
        self.qa_chain: RetrievalQA | None = None
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", " ", ""],
        )

    def ingest_pdf(self, pdf_path: str) -> int:
        """Load a PDF, split into chunks, embed and store in ChromaDB.

        Args:
            pdf_path: Absolute or relative path to the PDF file.

        Returns:
            Number of chunks stored.
        """
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        chunks = self._splitter.split_documents(documents)

        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=CHROMA_DIR,
        )
        self._build_chain()
        return len(chunks)

    def _build_chain(self) -> None:
        """Initialise the RetrievalQA chain from the current vectorstore."""
        if self.vectorstore is None:
            raise RuntimeError("No documents ingested yet. Call ingest_pdf() first.")

        retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4},
        )
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": CUSTOM_PROMPT},
            return_source_documents=True,
        )

    def load_existing(self) -> bool:
        """Load a previously persisted ChromaDB collection.

        Returns:
            True if an existing collection was found and loaded.
        """
        if not Path(CHROMA_DIR).exists():
            return False
        self.vectorstore = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=self.embeddings,
        )
        if self.vectorstore._collection.count() == 0:
            return False
        self._build_chain()
        return True

    def query(self, question: str) -> dict[str, Any]:
        """Answer a question using the RAG pipeline.

        Args:
            question: Natural-language question about the document.

        Returns:
            Dict with keys: answer (str), sources (list[str]).
        """
        if self.qa_chain is None:
            raise RuntimeError("No document loaded. Upload a PDF first.")

        result = self.qa_chain.invoke({"query": question})
        sources = list(
            {doc.metadata.get("source", "unknown") for doc in result.get("source_documents", [])}
        )
        return {"answer": result["result"], "sources": sources}

    def clear(self) -> None:
        """Delete the ChromaDB collection and reset state."""
        import shutil
        if Path(CHROMA_DIR).exists():
            shutil.rmtree(CHROMA_DIR)
        self.vectorstore = None
        self.qa_chain = None
