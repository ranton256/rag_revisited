"""
Unit tests for document processing components.

Tests text splitting, document loading, and processing pipeline.
"""
import pytest
import tempfile
import os
from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Import application modules
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))

from splitter import split_documents
from local_loader import load_txt_files, list_txt_files


class TestTextSplitter:
    """Test text splitting functionality."""
    
    def test_split_documents_basic(self):
        """Test basic document splitting."""
        # Create test documents
        docs = [
            Document(page_content="This is a test document. " * 100, metadata={"source": "test1"}),
            Document(page_content="Another test document. " * 100, metadata={"source": "test2"})
        ]
        
        chunks = split_documents(docs)
        
        # Verify chunks are created (should be same or more)
        assert len(chunks) >= len(docs)
        
        # Verify all chunks are Document objects
        for chunk in chunks:
            assert isinstance(chunk, Document)
            assert len(chunk.page_content) > 0
    
    def test_split_documents_empty_input(self):
        """Test splitting with empty document list."""
        chunks = split_documents([])
        assert len(chunks) == 0
    
    def test_split_documents_single_short(self):
        """Test splitting single short document."""
        docs = [Document(page_content="Short text", metadata={"source": "test"})]
        chunks = split_documents(docs)
        
        assert len(chunks) == 1
        assert chunks[0].page_content == "Short text"


class TestDocumentLoader:
    """Test document loading functionality."""
    
    def test_load_txt_files_with_test_data(self):
        """Test loading with actual test files."""
        # Create temporary directory with test files
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create test files
            test_files = {
                "test1.txt": "First test document content.",
                "test2.txt": "Second test document content.", 
                "not_txt.pdf": "This should be ignored",
                "test3.txt": "Third test document content."
            }
            
            for filename, content in test_files.items():
                with open(os.path.join(temp_dir, filename), 'w') as f:
                    f.write(content)
            
            # Test loading txt files from this directory
            docs = load_txt_files(temp_dir)
            
            # Should load only .txt files
            assert len(docs) == 3
            
            # Verify content
            contents = [doc.page_content for doc in docs]
            assert "First test document content." in contents
            assert "Second test document content." in contents 
            assert "Third test document content." in contents
            
            # Verify metadata
            for doc in docs:
                assert "source" in doc.metadata
    
    def test_load_txt_files_no_data_dir(self):
        """Test loading when data directory doesn't exist."""
        docs = load_txt_files("/nonexistent/directory")
        assert len(docs) == 0
    
    def test_list_txt_files(self):
        """Test listing txt files."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create test files
            test_files = ["file1.txt", "file2.txt", "ignored.pdf"]
            for filename in test_files:
                with open(os.path.join(temp_dir, filename), 'w') as f:
                    f.write("content")
            
            # List txt files
            txt_files = list(list_txt_files(temp_dir))
            
            # Should find only txt files
            assert len(txt_files) == 2
            assert all(f.endswith('.txt') for f in txt_files)


class TestDocumentProcessingIntegration:
    """Integration tests for document processing pipeline."""
    
    def test_load_and_split_pipeline(self):
        """Test complete load and split pipeline."""
        # Create temporary files
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create a longer test document
            long_content = "This is a test document. " * 100
            with open(os.path.join(temp_dir, "long_doc.txt"), 'w') as f:
                f.write(long_content)
            
            # Load documents
            docs = load_txt_files(temp_dir)
            
            # Split documents
            chunks = split_documents(docs)
            
            # Verify pipeline worked
            assert len(docs) == 1
            assert len(chunks) >= 1  # Should be split into at least one chunk
            
            # Verify all chunks are valid
            for chunk in chunks:
                assert isinstance(chunk, Document)
                assert len(chunk.page_content) > 0


if __name__ == "__main__":
    pytest.main([__file__])