"""
Pytest configuration and shared fixtures for RAG application tests.
"""
import pytest
import tempfile
import os
from pathlib import Path
from unittest.mock import Mock

from langchain_core.documents import Document


@pytest.fixture
def sample_documents():
    """Fixture providing sample documents for testing."""
    return [
        Document(
            page_content="Machine learning is a method of data analysis that automates analytical model building.",
            metadata={"source": "ml_basics.txt", "topic": "machine_learning"}
        ),
        Document(
            page_content="Python is an interpreted, high-level programming language with dynamic semantics.",
            metadata={"source": "python_intro.txt", "topic": "programming"}
        ),
        Document(
            page_content="Natural language processing (NLP) is a branch of artificial intelligence.",
            metadata={"source": "nlp_overview.txt", "topic": "nlp"}
        ),
        Document(
            page_content="The scikit-learn library provides simple and efficient tools for machine learning.",
            metadata={"source": "sklearn_guide.txt", "topic": "tools"}
        )
    ]


@pytest.fixture
def large_document():
    """Fixture providing a large document for testing chunking."""
    content = "This is a test sentence for document chunking. " * 200  # ~9KB
    return Document(
        page_content=content,
        metadata={"source": "large_doc.txt", "size": "large"}
    )


@pytest.fixture
def temp_data_dir():
    """Fixture providing a temporary directory with test data files."""
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create test files
        test_files = {
            "nutrition_facts.txt": "Calories are a measure of energy. Proteins help build muscle.",
            "cooking_tips.txt": "Always preheat your oven before baking. Salt enhances flavor.",
            "meal_planning.txt": "Plan your meals weekly to save time and money.",
            "not_a_txt.pdf": "This should be ignored by txt loaders."
        }
        
        for filename, content in test_files.items():
            filepath = Path(temp_dir) / filename
            filepath.write_text(content)
        
        yield temp_dir


@pytest.fixture
def mock_embeddings():
    """Fixture providing mock embeddings for testing."""
    mock_embeddings = Mock()
    mock_embeddings.embed_documents.return_value = [
        [0.1, 0.2, 0.3] * 100,  # Mock embedding vectors
        [0.4, 0.5, 0.6] * 100,
        [0.7, 0.8, 0.9] * 100
    ]
    mock_embeddings.embed_query.return_value = [0.1, 0.2, 0.3] * 100
    return mock_embeddings


@pytest.fixture
def mock_vector_store():
    """Fixture providing mock vector store for testing."""
    mock_vs = Mock()
    mock_vs.add_documents.return_value = None
    mock_vs.similarity_search.return_value = [
        Document(page_content="Relevant document 1", metadata={"score": 0.9}),
        Document(page_content="Relevant document 2", metadata={"score": 0.7})
    ]
    mock_vs.as_retriever.return_value = Mock()
    return mock_vs


@pytest.fixture
def mock_llm():
    """Fixture providing mock LLM for testing chains."""
    mock_llm = Mock()
    mock_llm.invoke.return_value = "This is a mock LLM response."
    return mock_llm


@pytest.fixture
def test_queries():
    """Fixture providing test queries for retrieval testing."""
    return {
        "factual": "What is machine learning?",
        "complex": "How does natural language processing relate to machine learning in Python?",
        "specific": "What are the benefits of using scikit-learn?",
        "broad": "Tell me about artificial intelligence",
        "empty": "",
        "nonsense": "xyzabc123 random gibberish query"
    }


@pytest.fixture(autouse=True)
def env_setup():
    """Auto-use fixture to set up test environment variables."""
    # Set test environment variables
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    # Clear any existing API keys to prevent accidental API calls during testing
    test_env_vars = ["OPENAI_API_KEY", "HUGGINGFACEHUB_API_TOKEN"]
    original_values = {}
    
    for var in test_env_vars:
        original_values[var] = os.environ.get(var)
        if var in os.environ:
            del os.environ[var]
    
    yield
    
    # Restore original environment variables
    for var, value in original_values.items():
        if value is not None:
            os.environ[var] = value


@pytest.fixture
def skip_slow():
    """Fixture to skip slow tests unless specifically requested."""
    return pytest.mark.skipif(
        not pytest.config.getoption("--run-slow", default=False),
        reason="Slow test skipped (use --run-slow to run)"
    )


def pytest_addoption(parser):
    """Add custom command line options for pytest."""
    parser.addoption(
        "--run-slow", 
        action="store_true", 
        default=False, 
        help="Run slow tests"
    )
    parser.addoption(
        "--run-integration", 
        action="store_true", 
        default=False, 
        help="Run integration tests"
    )


def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line(
        "markers", "slow: mark test as slow"
    )
    config.addinivalue_line(
        "markers", "integration: mark test as integration test"
    )
    config.addinivalue_line(
        "markers", "requires_api: mark test as requiring API keys"
    )


def pytest_collection_modifyitems(config, items):
    """Modify test collection based on command line options."""
    if not config.getoption("--run-slow"):
        skip_slow = pytest.mark.skip(reason="Slow test skipped (use --run-slow)")
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(skip_slow)
    
    if not config.getoption("--run-integration"):
        skip_integration = pytest.mark.skip(reason="Integration test skipped (use --run-integration)")
        for item in items:
            if "integration" in item.keywords:
                item.add_marker(skip_integration)