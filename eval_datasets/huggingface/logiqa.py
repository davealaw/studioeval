import logging
import time

from tqdm import tqdm

from models.inference import add_token_speed, query_model
from utils.data_loading import load_dataset_with_config
from utils.details_writer import DetailsWriter
from utils.stop_reasons import StopReasonTally
from utils.text_parsing import extract_letter

logger = logging.getLogger(__name__)


def evaluate_logiqa(
    model_id,
    dataset_path="lucasmccabe/logiqa",
    dataset_name="logiqa",
    subset=None,
    split="validation",
    seed=42,
    sample_size=100,
    *,
    model_client=None,
):
    """
    Evaluate the LogiQA (logical comprehension problems) dataset with a language model.

    Args:
        model_id (str): Identifier for the model to query.
        dataset_path (str): Path to the LogiQA dataset.
        dataset_name (str): Name of the dataset for logging.
        subset (str): Optional subset of the dataset to evaluate.
        split (str): Dataset split to evaluate (default is "validation").
        seed (int): Random seed for reproducibility.
        sample_size (int): Number of samples to evaluate, 0 means all.

    Returns:
        dict: Evaluation results including accuracy and tokens per second.
    """
    dataset = load_dataset_with_config(
        dataset_path,
        subset=subset,
        split=split,
        seed=seed,
        sample_size=sample_size,
        revision="refs/convert/parquet",
    )

    correct = 0
    total = 0
    skipped = 0
    tokens_per_second_total = 0

    tally = StopReasonTally()
    with DetailsWriter(dataset_name, model_id) as details:
        for item in tqdm(dataset, desc=f"⏳ Evaluating {dataset_name}"):
            # Extract Question details
            context = item["context"].strip()
            options = item["options"]
            question = item["query"].strip()
            expected = chr(65 + int(item["correct_option"]))

            option_labels = ["A", "B", "C", "D"]

            if expected not in option_labels or len(options) != 4:
                skipped += 1
                continue

            formatted_choices = "\n".join(
                [
                    f"{label}. {opt.strip()}"
                    for label, opt in zip(option_labels, options)
                ]
            )

            full_prompt = (
                "Read the following passage and answer the multiple-choice "
                "question.\n"
                "Only respond with the letter (A, B, C or D) prefixed with "
                "'Answer:'. Do not explain your answer.\n\n"
                f"Passage:\n{context}\n\n"
                f"Question:\n{question}\n\n"
                f"Choices:\n{formatted_choices}\n\n"
                "Answer:"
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
