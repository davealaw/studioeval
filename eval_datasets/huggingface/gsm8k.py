import logging
import time

from tqdm import tqdm

from models.inference import add_token_speed, query_model
from utils.data_loading import load_dataset_with_config
from utils.details_writer import DetailsWriter
from utils.stop_reasons import StopReasonTally
from utils.text_parsing import extract_answer_from_solution, extract_numeric_answer

logger = logging.getLogger(__name__)


def evaluate_gsm8k_dataset(
    model_id,
    dataset_path="tinyBenchmarks/tinyGSM8k",
    dataset_name="tinyGSM8k",
    subset=None,
    split="test",
    seed=42,
    sample_size=0,
    *,
    model_client=None,
):
    """
    Evaluate the GSM8K (Grade School Math 8K) dataset with a language model.

    Args:
        model_id (str): Identifier for the model to query.
        dataset_path (str): Path to the GSM8K dataset.
        dataset_name (str): Name of the dataset for logging.
        subset (str): Optional subset of the dataset to evaluate.
        split (str): Dataset split to evaluate (default is "test").
        seed (int): Random seed for reproducibility.
        sample_size (int): Number of samples to evaluate, 0 means all.

    Returns:
        dict: Evaluation results including accuracy and tokens per second.
    """
    dataset = load_dataset_with_config(
        dataset_path, subset=subset, split=split, seed=seed, sample_size=sample_size
    )

    total = 0
    correct = 0
    skipped = 0
    tokens_per_second_total = 0

    tally = StopReasonTally()
    with DetailsWriter(dataset_name, model_id) as details:
        for item in tqdm(dataset, desc=f"⏳ Evaluating {dataset_name}"):
            # Extract Question details
            question = item.get("question", "").strip()
            expected_solution = item.get("answer", "").strip()
            expected_answer = extract_answer_from_solution(expected_solution)

            if not question or expected_answer is None:
                skipped += 1
                continue

            # Prompt for model
            full_prompt = (
                "Solve the following math problem. Show your work, and end your "
                "answer with only the final numeric value, using this format:\n"
                "Answer: numeric result\n"
                f"Problem: {question}\n"
            )

            # Query model
            model_output, stats = query_model(
                full_prompt, model_key=model_id, current=total, client=model_client
            )
            model_output = model_output.strip()
            tokens_per_second_total = add_token_speed(tokens_per_second_total, stats)
            tally.add(stats)

            # Gather results
            predicted = extract_numeric_answer(model_output)
            is_correct = (
                predicted is not None and abs(predicted - expected_answer) < 1e-3
            )
            details.add(
                index=total,
                item_id=item.get("id"),
                question=question,
                prompt=full_prompt,
                expected=expected_answer,
                raw_output=model_output,
                extracted=predicted,
                correct=is_correct,
                stats=stats,
            )

            if is_correct:
                correct += 1
            total += 1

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
