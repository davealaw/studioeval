import logging
import time
from typing import Any, Optional

from tqdm import tqdm

from models.inference import add_token_speed, query_model
from utils.data_loading import load_json_dataset_with_config
from utils.details_writer import DetailsWriter
from utils.grammar_scoring import extract_answer, is_accepted_any
from utils.stop_reasons import StopReasonTally

logger = logging.getLogger(__name__)

PROMPT = (
    "Correct any grammar, spelling, or punctuation errors in the following "
    "sentence, following modern and inclusive American English conventions. "
    "Make only the changes needed to fix errors; do not rephrase or restyle "
    "the sentence. If the sentence is already correct, return it unchanged. "
    "Only return the corrected sentence prefixed by 'Corrected:'. Do not "
    "explain your answer.\n\n"
    "Sentence: {question}\nCorrected:"
)


def _run_grammar(
    model_id: str,
    jsonl_path: str,
    dataset_name: str,
    seed: int,
    sample_size: int,
    sleep: bool,
    model_client,
) -> dict[str, Any]:
    dataset = load_json_dataset_with_config(
        jsonl_path, seed=seed, sample_size=sample_size
    )

    total = 0
    correct = 0
    skipped = 0
    tally = StopReasonTally()
    tokens_per_second_total: Optional[float] = 0

    with DetailsWriter(dataset_name, model_id) as details:
        for item in tqdm(dataset, desc=f"⏳ Evaluating {dataset_name}"):
            question = item.get("question", "").strip()
            # "answers" lists every accepted correction; a single "answer"
            # string is also accepted for simple custom datasets.
            raw_answers = item.get("answers") or [item.get("answer")]
            answers = [a.strip() for a in raw_answers if a and a.strip()]

            if not question or not answers:
                skipped += 1
                continue

            prompt = PROMPT.format(question=question)
            model_output, stats = query_model(
                prompt,
                model_key=model_id,
                current=total,
                client=model_client,
            )
            model_output = model_output.strip()
            tokens_per_second_total = add_token_speed(tokens_per_second_total, stats)
            tally.add(stats)

            predicted = extract_answer(model_output)
            is_correct = is_accepted_any(answers, predicted)
            details.add(
                index=total,
                item_id=item.get("id"),
                question=question,
                prompt=prompt,
                expected=answers,
                raw_output=model_output,
                extracted=predicted,
                correct=is_correct,
                stats=stats,
            )

            if is_correct:
                correct += 1
            total += 1

            if sleep:
                time.sleep(0.1)

    tally.warn(dataset_name)

    return {
        "dataset": dataset_name,
        "correct": correct,
        "total": total,
        "skipped": skipped,
        "accuracy": round((correct / total * 100), 2) if total > 0 else 0.0,
        "tok_per_sec": None
        if tokens_per_second_total is None
        else (tokens_per_second_total / total if total > 0 else 0),
    }


def evaluate_grammar_dataset(
    model_id,
    jsonl_path="eval_datasets/custom/data/grammar_dataset.jsonl",
    dataset_name="grammar",
    seed=42,
    sample_size=0,
    sleep=True,
    model_client=None,
    **kwargs,
):
    """
    Evaluate the grammar correction dataset.

    The model gets a minimal-edit prompt and is scored against every accepted
    answer for an item. Extraction ignores reasoning and trailing
    explanations; matching ignores formatting such as wrapping quotes or bold,
    contractions, extra spaces and a missing final period.

    Args:
        model_id (str): Identifier for the model to query.
        jsonl_path (str): Path to the JSONL dataset file.
        dataset_name (str): Name of the dataset for logging and details.
        seed (int): Random seed for reproducibility.
        sample_size (int): Number of samples to evaluate, 0 means all.
        sleep (bool): Pause briefly between requests.
        model_client: Optional client used instead of the default backend.
        **kwargs: Additional keyword arguments.

    Returns:
        dict: Evaluation results including accuracy and tokens per second.
    """
    return _run_grammar(
        model_id, jsonl_path, dataset_name, seed, sample_size, sleep, model_client
    )
