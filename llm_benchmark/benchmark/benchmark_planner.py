"""
Benchmark planning module for LLM performance testing.

Contains logic for generating benchmark test plans based on model configurations.
"""

import logging
from math import log

from pydantic import BaseModel, Field

from llm_benchmark.benchmark.memory_calculator import (
    calc_memory,
    calc_model_memory,
    calc_working_memory,
)
from llm_benchmark.benchmark.models import BenchmarkSettings
from llm_benchmark.benchmark_types import (
    PlannerMode,
    ModelDefinition,
    RunCountFactorMode,
)

logger: logging.Logger = logging.getLogger(__name__)


class TestWithComplexity(BaseModel):
    """Represents a benchmark test case with associated complexity metric."""

    class Config:
        """Pydantic configuration for TestWithComplexity."""

        frozen = True

    model: ModelDefinition = Field(description="Model definition for the benchmark.")
    context: int = Field(description="Context length")
    batch: int = Field(description="Batch size")
    complexity: int = Field(description="Complexity of the test")
    complexity_model: int = Field(description="Complexity of the model")
    complexity_working: int = Field(description="Complexity of the working memory")


def generate_sampled_benchmark_plan(
    tests: list[TestWithComplexity],
) -> list[TestWithComplexity]:
    """
    Generate a sampled benchmark plan from all possible test cases.

    Args:
        tests: List of all possible test cases with complexity metrics

    Returns:
        List of selected test cases representing key points in the complexity space

    """
    # Find median values
    sorted_models = sorted({t.model for t in tests}, key=lambda x: x.size_b)
    sorted_contexts = sorted({t.context for t in tests})
    sorted_batches = sorted({t.batch for t in tests})

    min_model = sorted_models[0]
    min_context = sorted_contexts[0]
    min_batch = sorted_batches[0]

    mid_model = sorted_models[len(sorted_models) // 2]
    mid_context = sorted_contexts[len(sorted_contexts) // 2]
    mid_batch = sorted_batches[len(sorted_batches) // 2]

    max_model = sorted_models[-1]
    max_context = sorted_contexts[-1]
    max_batch = sorted_batches[-1]

    logger.info(
        f"Minimal model: {min_model} (com), "
        f"Median model: {mid_model}, "
        f"Maximal model: {max_model}"
    )
    logger.info(
        f"Minimal context: {min_context}, "
        f"Median context: {mid_context}, "
        f"Maximal context: {max_context}"
    )
    logger.info(
        f"Minimal batch: {min_batch}, "
        f"Median batch: {mid_batch}, "
        f"Maximal batch: {max_batch}"
    )

    test_plan: set[TestWithComplexity] = set()

    # 1. Base points
    test_plan.update([t for t in tests if t.model == mid_model])
    test_plan.update([t for t in tests if t.context == mid_context])
    test_plan.update([t for t in tests if t.batch == mid_batch])

    # 2. Boundary points (only add those not already in the list)
    test_plan.add(tests[0])  # Minimum complexity
    test_plan.add(tests[-1])  # Maximum complexity

    # Min batch, max complexity
    test_plan.add([t for t in tests if t.batch == min_batch][-1])
    # Max batch, min complexity
    test_plan.add(next(t for t in tests if t.batch == max_batch))
    # Max batch, max complexity
    test_plan.add([t for t in tests if t.batch == max_batch][-1])

    # Min context, max complexity
    test_plan.add([t for t in tests if t.context == min_context][-1])
    # Max context, min complexity
    test_plan.add(next(t for t in tests if t.context == max_context))
    # Max context, max complexity
    test_plan.add([t for t in tests if t.context == max_context][-1])

    # Min model, max complexity
    test_plan.add([t for t in tests if t.model == min_model][-1])
    # Max model, min complexity
    test_plan.add(next(t for t in tests if t.model == max_model))
    # Max model, max complexity
    test_plan.add([t for t in tests if t.model == max_model][-1])

    return sorted(test_plan, key=lambda x: x.complexity)


def generate_benchmark_plan(
    models: list[ModelDefinition],
    kvcache_bits_per_param: int,
    context_sizes: list[int],
    batch_sizes: list[int],
    prompt_len: int,
    complexity_limit: int | None = None,
    planner_mode: PlannerMode = PlannerMode.FULL,
    run_count: int = 2,
    run_count_factor_mode: RunCountFactorMode = RunCountFactorMode.EQUAL_COMPLEXITY_LOG,
) -> list[BenchmarkSettings]:
    """
    Generate benchmark test plan based on input parameters.

    Args:
        models: List of model definitions to test
        kvcache_bits_per_param: Bits per parameter for the kv-cache
        context_sizes: List of context lengths to test
        batch_sizes: List of batch sizes to test
        prompt_len: Length of prompt to use in tests
        complexity_limit: Optional maximum complexity limit for tests
        planner_mode: Type of benchmark to run (FULL, MINIMAL, SAMPLED)

    Returns:
        List of BenchmarkSettings for the test plan

    """
    tests = [
        TestWithComplexity(
            model=m,
            context=c,
            batch=b,
            complexity=calc_memory(m, kvcache_bits_per_param, c, b),
            complexity_model=calc_model_memory(m),
            complexity_working=calc_working_memory(m, kvcache_bits_per_param, c, b),
        )
        for m in models
        for c in context_sizes
        for b in batch_sizes
    ]

    tests = sorted(tests, key=lambda x: x.complexity)
    if complexity_limit is None:
        complexity_limit = tests[-1].complexity
    tests = [t for t in tests if t.complexity <= complexity_limit]

    logger.info(
        f"Filtered tests with complexity limit {complexity_limit}: "
        f"{len(tests)} out of {len(models) * len(context_sizes) * len(batch_sizes)}"
    )

    test_plan: list[TestWithComplexity]

    if planner_mode == PlannerMode.SAMPLED:
        test_plan = generate_sampled_benchmark_plan(tests)
    elif planner_mode == PlannerMode.FULL:
        test_plan = tests
    elif planner_mode == PlannerMode.MINIMAL:
        test_plan = tests[:5]
    else:
        raise ValueError(
            "Unknown benchmark type: "
            f"{planner_mode}. Supported types are: "
            "FULL, MINIMAL, SAMPLED."
        )

    logger.info(
        f"Generated benchmark plan: {len(test_plan)} tests:\n"
        f"{'\n'.join(str(x) for x in test_plan)}"
    )

    return [
        BenchmarkSettings(
            model=test.model,
            context_length=test.context,
            batch_size=test.batch,
            prompt_len=prompt_len,
            run_count=int(
                run_count
                * (
                    1
                    + log(
                        (complexity_limit - test.complexity_model)
                        // test.complexity_working
                    )
                )
                if run_count_factor_mode == RunCountFactorMode.EQUAL_COMPLEXITY_LOG
                else run_count
            ),
        )
        for test in test_plan
    ]
