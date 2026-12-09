import logging
import time

from tqdm import tqdm

from models.inference import add_token_speed, query_model
from utils.data_loading import load_json_dataset_with_config
from utils.details_writer import DetailsWriter
from utils.stop_reasons import StopReasonTally
from utils.text_parsing import extract_letter

logger = logging.getLogger(__name__)


def evaluate_custom_mcq(
    model_id,
    jsonl_path="coding_mcq_dataset.jsonl",
    dataset_name="coding_mcq",
    seed=42,
    sample_size=0,
    sleep=True,
    model_client=None,
    **kwargs,
):
    """
    Evaluate a custom multiple-choice question dataset using a language model.

    Args:
        model_id (str): Identifier for the model to query.
        jsonl_path (str): Path to the JSONL dataset file.
        dataset_name (str): Name of the dataset for logging.
        seed (int): Random seed for reproducibility.
        sample_size (int): Number of samples to evaluate, 0 means all.
        **kwargs: Additional keyword arguments.

    Returns:
        dict: Evaluation results including accuracy and tokens per second.
    """
    dataset = load_json_dataset_with_config(
        jsonl_path, seed=seed, sample_size=sample_size
    )

    if dataset is None:
        logger.error("Aborting evaluation due to dataset loading failure.")
        return

    correct = 0
    total = 0
    skipped = 0
    tokens_per_second_total = 0

    tally = StopReasonTally()
    with DetailsWriter(dataset_name, model_id) as details:
        for item in tqdm(dataset, desc=f"⏳ Evaluating {dataset_name}"):
            # Extract Question details
            question = item.get("question", "").strip()
            choices = item.get("choices", {})
            expected = item.get("answer", "").strip().upper()

            if (
                not question
                or not expected
                or expected not in choices
                or len(choices) != 4
            ):
                skipped += 1
                continue

            formatted_choices = "\n".join([f"{k}. {v}" for k, v in choices.items()])

            full_prompt = (
                "Answer the following multiple-choice question.\n"
                "Only respond with the letter (A, B, C, or D) prefixed with "
                "'Answer:'. Do not explain your answer.\n\n"
                f"Question:\n{question}\n\nChoices:\n{formatted_choices}\n\nAnswer:"
            )

            # Query model
            model_output, stats = query_model(
                full_prompt, model_key=model_id, current=total, client=model_client
            )
            tokens_per_second_total = add_token_speed(tokens_per_second_total, stats)
            tally.add(stats)

            # Gather results
            predicted = extract_letter(model_output)
            is_correct = predicted == expected
            details.add(
                index=total,
                item_id=item.get("id"),
                question=question,
                prompt=full_prompt,
                expected=expected,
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
