import logging

from pydantic import BaseModel, Field

from llm_benchmark.benchmark.benchmark_types import BenchmarkSettings, BenchmarkType
from llm_benchmark.benchmark.memory_calculator import calc_memory
from llm_benchmark.benchmark_types import ModelDefinition

logger: logging.Logger = logging.getLogger(__name__)


class TestWithComplexity(BaseModel):
    class Config:
        frozen = True

    model: ModelDefinition = Field(
        description="Model definition for the benchmark.")
    context: int = Field(description="Context length")
    batch: int = Field(description="Batch size")
    complexity: int = Field(description="Complexity of the test")


def generate_sampled_benchmark_plan(
    tests: list[TestWithComplexity],
) -> list[TestWithComplexity]:

    # Находим медианные значения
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
        f"Minimal model: {min_model} (com), Median model: {mid_model}, Maximal model: {max_model}")
    logger.info(
        f"Minimal context: {min_context}, Median context: {mid_context}, Maximal context: {max_context}")
    logger.info(
        f"Minimal batch: {min_batch}, Median batch: {mid_batch}, Maximal batch: {max_batch}")

    test_plan: set[TestWithComplexity] = set()

    # 1. Базовые точки
    test_plan.update([t for t in tests if t.model == mid_model])
    test_plan.update([t for t in tests if t.context == mid_context])
    test_plan.update([t for t in tests if t.batch == mid_batch])

    # 2. Граничные точки (добавляем только те, которых еще нет в списке)
    test_plan.add(tests[0])  # Минимальная сложность
    test_plan.add(tests[-1])  # Максимальная сложность

    # Минимальный батч, максимальная сложность
    test_plan.add([t for t in tests if t.batch == min_batch][-1])
    # Максимальный батч, минимальная сложность
    test_plan.add([t for t in tests if t.batch == max_batch][0])
    # Максимальный батч, максимальная сложность
    test_plan.add([t for t in tests if t.batch == max_batch][-1])

    # Минимальный контекст, максимальная сложность
    test_plan.add([t for t in tests if t.context == min_context][-1])
    # Максимальный контекст, минимальная сложность
    test_plan.add([t for t in tests if t.context == max_context][0])
    # Максимальный контекст, максимальная сложность
    test_plan.add([t for t in tests if t.context == max_context][-1])

    # Минимальная модель, максимальная сложность
    test_plan.add([t for t in tests if t.model == min_model][-1])
    # Максимальная модель, минимальная сложность
    test_plan.add([t for t in tests if t.model == max_model][0])
    # Максимальная модель, максимальная сложность
    test_plan.add([t for t in tests if t.model == max_model][-1])

    return sorted(test_plan, key=lambda x: x.complexity)


def generate_benchmark_plan(
    models: list[ModelDefinition],
    context_sizes: list[int],
    batch_sizes: list[int],
    prompt_len: int,
    complexity_limit: int = None,
    benchmark_type: BenchmarkType = BenchmarkType.FULL
) -> list[BenchmarkSettings]:

    tests = [TestWithComplexity(model=m, context=c, batch=b, complexity=calc_memory(m, c, b))
             for m in models
             for c in context_sizes
             for b in batch_sizes]

    if complexity_limit:
        tests = [
            t for t in tests if t.complexity <= complexity_limit]

    tests = sorted(
        tests, key=lambda x: x.complexity)

    logger.info(
        f"Filtered tests with complexity limit {complexity_limit}: {len(tests)} out of {len(models) * len(context_sizes) * len(batch_sizes)}")

    test_plan: list[TestWithComplexity]

    if benchmark_type == BenchmarkType.SAMPLED:
        test_plan = generate_sampled_benchmark_plan(tests)
    elif benchmark_type == BenchmarkType.FULL:
        test_plan = tests
    elif benchmark_type == BenchmarkType.MINIMAL:
        test_plan = tests[:5]

    else:
        raise ValueError(
            f"Unknown benchmark type: {benchmark_type}. Supported types are: FULL, MINIMAL, SAMPLED.")

    logger.info(
        f"Generated benchmark plan: {len(test_plan)} tests:\n{'\n'.join([str(x) for x in test_plan])}")

    return [BenchmarkSettings(
        model=test.model,
        context_length=test.context,
        batch_size=test.batch,
        prompt_len=prompt_len,
    ) for test in test_plan]