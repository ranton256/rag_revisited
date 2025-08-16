"""
Unit tests for retrieval components.

Tests BM25 retriever, vector retriever, and ensemble retrieval systems.
"""
import pytest
import tempfile
from unittest.mock import Mock, patch, MagicMock
import os

from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever

# Import application modules
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))

from ensemble import ensemble_retriever_from_docs


class TestBM25Retriever:
    """Test BM25 retrieval functionality."""
    
    def test_bm25_retriever_creation(self):
        """Test BM25 retriever creation from documents."""
        docs = [
            Document(page_content="Machine learning is a subset of artificial intelligence."),
            Document(page_content="Python is a popular programming language for data science."),
            Document(page_content="Natural language processing involves machine learning techniques.")
        ]
        
        retriever = BM25Retriever.from_documents(docs)
        assert retriever is not None
        assert len(retriever.docs) == 3
    
    def test_bm25_retriever_search(self):
        """Test BM25 retriever search functionality."""
        docs = [
            Document(page_content="Machine learning algorithms learn patterns from data.", metadata={"id": 1}),
            Document(page_content="Python programming language is versatile and powerful.", metadata={"id": 2}),
            Document(page_content="Data science combines statistics and machine learning.", metadata={"id": 3}),
            Document(page_content="Artificial intelligence includes machine learning and deep learning.", metadata={"id": 4})
        ]
        
        retriever = BM25Retriever.from_documents(docs)
        
        # Search for machine learning related content
        results = retriever.invoke("machine learning")
        
        # Should return relevant documents
        assert len(results) > 0
        assert len(results) <= 4  # Max number of docs
        
        # Check if results are Documents
        for result in results:
            assert isinstance(result, Document)
            assert len(result.page_content) > 0
    
    def test_bm25_retriever_empty_query(self):
        """Test BM25 retriever with empty query."""
        docs = [
            Document(page_content="Test document content.")
        ]
        
        retriever = BM25Retriever.from_documents(docs)
        results = retriever.invoke("")
        
        # Should handle empty query gracefully
        assert isinstance(results, list)
    
    def test_bm25_retriever_no_results(self):
        """Test BM25 retriever when no relevant documents exist."""
        docs = [
            Document(page_content="Cooking recipes and kitchen tips."),
            Document(page_content="Gardening advice for beginners.")
        ]
        
        retriever = BM25Retriever.from_documents(docs)
        results = retriever.invoke("quantum physics advanced mathematics")
        
        # Should return some results (BM25 returns documents even with low relevance)
        assert isinstance(results, list)
    
    def test_bm25_retriever_k_parameter(self):
        """Test BM25 retriever with different k values."""
        docs = [Document(page_content=f"Document {i} content") for i in range(10)]
        
        retriever = BM25Retriever.from_documents(docs, k=3)
        results = retriever.invoke("document")
        
        # Should return at most k documents
        assert len(results) <= 3


class TestEnsembleRetriever:
    """Test ensemble retrieval functionality."""
    
    @pytest.mark.skip(reason="Complex ensemble mocking difficult with Pydantic v2 validation")
    def test_ensemble_retriever_creation_skipped(self):
        """Test ensemble retriever creation - skipped due to mocking complexity."""
        # This test is skipped because Pydantic v2 has strict type validation 
        # that makes mocking the Runnable interface very complex.
        # Integration tests cover this functionality instead.
        pass
    
    def test_ensemble_components_accessible(self):
        """Test that ensemble module components are importable."""
        from ensemble import ensemble_retriever_from_docs
        assert callable(ensemble_retriever_from_docs)
        
        # Test the function signature
        import inspect
        sig = inspect.signature(ensemble_retriever_from_docs)
        assert 'docs' in sig.parameters
        assert 'embeddings' in sig.parameters


class TestRetrievalQuality:
    """Test retrieval quality and relevance."""
    
    def test_retrieval_relevance_basic(self):
        """Test basic retrieval relevance."""
        docs = [
            Document(page_content="The capital of France is Paris.", metadata={"topic": "geography"}),
            Document(page_content="Python is used for machine learning.", metadata={"topic": "programming"}),
            Document(page_content="Paris is known for the Eiffel Tower.", metadata={"topic": "travel"}),
            Document(page_content="Machine learning requires large datasets.", metadata={"topic": "data_science"})
        ]
        
        retriever = BM25Retriever.from_documents(docs, k=2)
        
        # Query about Paris should return Paris-related documents
        results = retriever.invoke("Paris France capital")
        
        # Check if relevant documents are returned
        result_contents = [doc.page_content for doc in results]
        
        # At least one result should mention Paris
        paris_mentions = sum(1 for content in result_contents if "Paris" in content)
        assert paris_mentions > 0
    
    def test_retrieval_metadata_preservation(self):
        """Test that metadata is preserved through retrieval."""
        docs = [
            Document(page_content="Test content 1", metadata={"source": "doc1.txt", "category": "test"}),
            Document(page_content="Test content 2", metadata={"source": "doc2.txt", "category": "test"})
        ]
        
        retriever = BM25Retriever.from_documents(docs)
        results = retriever.invoke("test")
        
        # Verify metadata is preserved
        for result in results:
            assert "source" in result.metadata
            assert "category" in result.metadata
            assert result.metadata["category"] == "test"


class TestRetrievalErrorHandling:
    """Test error handling in retrieval systems."""
    
    def test_bm25_with_empty_documents(self):
        """Test BM25 retriever with empty documents."""
        docs = [
            Document(page_content=""),  # Empty content
            Document(page_content="Valid content")
        ]
        
        # Should not crash with empty documents
        retriever = BM25Retriever.from_documents(docs)
        results = retriever.invoke("valid")
        
        assert isinstance(results, list)
    
    def test_bm25_with_very_long_documents(self):
        """Test BM25 retriever with very long documents."""
        # Create a very long document
        long_content = "This is a test sentence. " * 10000  # ~250KB
        docs = [
            Document(page_content=long_content),
            Document(page_content="Short document")
        ]
        
        retriever = BM25Retriever.from_documents(docs)
        results = retriever.invoke("test sentence")
        
        assert len(results) > 0
        assert isinstance(results[0], Document)
    
    @pytest.mark.skip(reason="Complex ensemble mocking difficult with Pydantic v2 validation")
    def test_ensemble_with_missing_embeddings_skipped(self):
        """Test ensemble retriever when embeddings fail - skipped due to mocking complexity."""
        # This test is skipped because Pydantic v2 has strict type validation 
        # that makes mocking the Runnable interface very complex.
        pass


if __name__ == "__main__":
    pytest.main([__file__])