"""Test Prompts for LLM Benchmark.

This module provides a collection of test prompts for benchmarking LLM models.
"""

import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Default test prompts for benchmarking
DEFAULT_PROMPTS = [
    "Explain the concept of artificial intelligence in simple terms.",
    "What are the key differences between machine learning and deep learning?",
    "Describe the potential impact of large language models on society.",
]

# Categorized prompts for different types of tasks
PROMPT_CATEGORIES = {
    "general_knowledge": [
        "Explain the concept of artificial intelligence in simple terms.",
        "What are the key differences between machine learning and deep learning?",
        "Describe the potential impact of large language models on society.",
        "What is the difference between supervised and unsupervised learning?",
        "Explain how neural networks work.",
    ],
    "reasoning": [
        "If a train travels at 60 mph for 3 hours, how far does it travel?",
        "A ball costs $1.05. A bat costs $100 more than the ball. How much does the bat cost?",
        "If it takes 5 machines 5 minutes to make 5 widgets, how long would it take 100 machines to make 100 widgets?",
        "Solve this logical puzzle: If all A are B, and some B are C, can we conclude that some A are C?",
        "What is the next number in the sequence: 2, 4, 8, 16, ...?",
    ],
    "creative": [
        "Write a short poem about artificial intelligence.",
        "Create a brief story about a robot learning to feel emotions.",
        "Imagine a world where AI has become sentient. Describe a day in this world.",
        "Write a dialogue between a human and an AI discussing the meaning of life.",
        "Describe a futuristic technology that doesn't exist yet but could in 50 years.",
    ],
    "code": [
        "Write a Python function to calculate the Fibonacci sequence.",
        "Create a simple JavaScript function that sorts an array of numbers.",
        "Write a SQL query to find the top 5 customers by purchase amount.",
        "Implement a binary search algorithm in the programming language of your choice.",
        "Write a regular expression to validate an email address.",
    ],
}

def get_default_prompts() -> List[str]:
    """Get the default list of test prompts.
    
    Returns:
        List of default test prompts.
    """
    return DEFAULT_PROMPTS.copy()

def get_prompts_by_category(category: str) -> List[str]:
    """Get test prompts by category.
    
    Args:
        category: The category of prompts to retrieve.
        
    Returns:
        List of prompts in the specified category.
        
    Raises:
        ValueError: If the category does not exist.
    """
    if category not in PROMPT_CATEGORIES:
        available_categories = ", ".join(PROMPT_CATEGORIES.keys())
        raise ValueError(
            f"Category '{category}' not found. Available categories: {available_categories}"
        )
    
    return PROMPT_CATEGORIES[category].copy()

def get_all_prompts() -> Dict[str, List[str]]:
    """Get all available test prompts organized by category.
    
    Returns:
        Dictionary mapping categories to lists of prompts.
    """
    return {category: prompts.copy() for category, prompts in PROMPT_CATEGORIES.items()}

def create_custom_prompt_set(
    categories: Optional[List[str]] = None,
    count_per_category: int = 2,
    include_defaults: bool = True
) -> List[str]:
    """Create a custom set of test prompts.
    
    Args:
        categories: List of categories to include prompts from.
        count_per_category: Number of prompts to include from each category.
        include_defaults: Whether to include the default prompts.
        
    Returns:
        List of selected test prompts.
    """
    result = []
    
    # Add default prompts if requested
    if include_defaults:
        result.extend(get_default_prompts())
    
    # If no categories specified, use all categories
    if not categories:
        categories = list(PROMPT_CATEGORIES.keys())
    
    # Add prompts from each requested category
    for category in categories:
        if category in PROMPT_CATEGORIES:
            category_prompts = PROMPT_CATEGORIES[category]
            # Take up to count_per_category prompts from this category
            selected_prompts = category_prompts[:min(count_per_category, len(category_prompts))]
            result.extend(selected_prompts)
        else:
            logger.warning(f"Ignoring unknown category: {category}")
    
    return result