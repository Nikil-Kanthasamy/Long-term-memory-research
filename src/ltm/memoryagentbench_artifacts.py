"""Shared structural validation for prepared MemoryAgentBench JSONL artifacts."""


def count_prepared_contexts_and_questions(prepared_rows):
    """Validate prepared context rows and return context/question counts."""
    if not isinstance(prepared_rows, list):
        raise ValueError("prepared JSONL rows must be a list")
    question_count = 0
    for index, row in enumerate(prepared_rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"prepared JSONL row {index} must be a JSON object")
        qa_pairs = row.get("qa_pairs")
        if not isinstance(qa_pairs, list):
            raise ValueError(f"prepared JSONL row {index} qa_pairs must be a list")
        question_count += len(qa_pairs)
    return len(prepared_rows), question_count
