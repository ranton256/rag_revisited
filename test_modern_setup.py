#!/usr/bin/env python3
"""
Test script to verify modern LangChain v0.3 setup works correctly
"""

import os
import tempfile
from pathlib import Path

def test_imports():
    """Test that all core imports work"""
    print("Testing imports...")
    
    try:
        # Core LangChain imports
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.documents import Document
        from langchain_core.vectorstores import VectorStore
        
        # LangChain community imports
        from langchain_community.retrievers import BM25Retriever
        from langchain_community.embeddings import HuggingFaceEmbeddings
        
        # Text splitters
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        
        # ChromaDB
        import chromadb
        from chromadb.config import Settings
        
        # Other packages
        import rank_bm25
        from rank_bm25 import BM25Okapi
        
        print("✅ All imports successful")
        return True
        
    except ImportError as e:
        print(f"❌ Import failed: {e}")
        return False

def test_text_splitter():
    """Test text splitter functionality"""
    print("\nTesting text splitter...")
    
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        
        text = "This is a test document. It contains multiple sentences. Each sentence is separated by periods."
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=50,
            chunk_overlap=10,
        )
        
        texts = text_splitter.split_text(text)
        print(f"✅ Text splitter working: {len(texts)} chunks created")
        return True
        
    except Exception as e:
        print(f"❌ Text splitter failed: {e}")
        return False

def test_bm25_retriever():
    """Test BM25 retriever functionality"""  
    print("\nTesting BM25 retriever...")
    
    try:
        from langchain_community.retrievers import BM25Retriever
        from langchain_core.documents import Document
        
        # Create test documents
        docs = [
            Document(page_content="This is about machine learning and AI."),
            Document(page_content="Python is a great programming language."),
            Document(page_content="Machine learning requires good data.")
        ]
        
        # Create BM25 retriever
        retriever = BM25Retriever.from_documents(docs)
        
        # Test retrieval
        results = retriever.get_relevant_documents("machine learning")
        
        print(f"✅ BM25 retriever working: {len(results)} documents retrieved")
        return True
        
    except Exception as e:
        print(f"❌ BM25 retriever failed: {e}")
        return False

def test_chromadb():
    """Test ChromaDB functionality"""
    print("\nTesting ChromaDB...")
    
    try:
        import chromadb
        from chromadb.config import Settings
        
        # Create a temporary directory for ChromaDB
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create ChromaDB client
            client = chromadb.PersistentClient(
                path=temp_dir,
                settings=Settings(anonymized_telemetry=False)
            )
            
            # Create collection
            collection = client.create_collection(
                name="test_collection",
                metadata={"description": "Test collection"}
            )
            
            # Add some documents
            collection.add(
                documents=[
                    "This is a test document about AI.",
                    "Another document about machine learning.",
                    "A third document about data science."
                ],
                metadatas=[
                    {"topic": "AI"},
                    {"topic": "ML"},
                    {"topic": "Data"}
                ],
                ids=["doc1", "doc2", "doc3"]
            )
            
            # Query the collection
            results = collection.query(
                query_texts=["artificial intelligence"],
                n_results=2
            )
            
            print(f"✅ ChromaDB working: {len(results['documents'][0])} documents found")
            return True
            
    except Exception as e:
        print(f"❌ ChromaDB failed: {e}")
        return False

def test_prompt_template():
    """Test prompt template functionality"""
    print("\nTesting prompt templates...")
    
    try:
        from langchain_core.prompts import ChatPromptTemplate
        
        # Create a prompt template
        prompt = ChatPromptTemplate.from_template(
            "Tell me about {topic} in {style} style."
        )
        
        # Format the prompt
        formatted = prompt.format(topic="AI", style="simple")
        
        print("✅ Prompt template working")
        return True
        
    except Exception as e:
        print(f"❌ Prompt template failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🧪 Testing Modern LangChain v0.3 Setup")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_text_splitter,
        test_bm25_retriever,
        test_chromadb,
        test_prompt_template
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
    
    print("\n" + "=" * 50)
    print(f"Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Modern setup is working correctly.")
        return True
    else:
        print(f"⚠️ {total - passed} tests failed. Setup needs attention.")
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)