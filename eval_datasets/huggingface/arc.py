import logging
import time
from string import ascii_uppercase

from tqdm import tqdm

from models.inference import add_token_speed, query_model
from utils.data_loading import load_dataset_with_config
from utils.details_writer import DetailsWriter
from utils.stop_reasons import StopReasonTally
from utils.text_parsing import extract_mcq_letter

logger = logging.getLogger(__name__)


def evaluate_arc(
    model_id,
    dataset_path="tinyBenchmarks/tinyAI2_arc",
    dataset_name="tinyARC",
    subset=None,
    split="test",
    seed=42,
    sample_size=0,
    *,
    model_client=None,
):
    """
    Evaluate the ARC (AI2 Reasoning Challenge) or compatible datasets with a
    language model.

    This evaluator supports:
    - ARC dataset (allenai/ai2_arc) with "question" field
    - OpenBookQA dataset (allenai/openbookqa) with "question_stem" field
    - Any dataset with similar MCQ structure and "answerKey" field

    Args:
        model_id (str): Identifier for the model to query.
        dataset_path (str): Path to the dataset (ARC, OpenBookQA, or compatible).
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
    tokens_per_second_total = 0.0

    tally = StopReasonTally()
    with DetailsWriter(dataset_name, model_id) as details:
        for item in tqdm(dataset, desc=f"⏳ Evaluating {dataset_name}"):
            # Handle both ARC ("question") and OpenBookQA ("question_stem") field names
            if "question" in item:
                question = item["question"].strip()
            elif "question_stem" in item:
                question = item["question_stem"].strip()
            else:
                logger.warning(f"No question field found in item: {list(item.keys())}")
                skipped += 1
                continue

            # Some ARC items label their choices 1-4 instead of A-D, and a few have
            # 3 or 5 choices. Present every item with letters and map the answer key.
            choices = item.get("choices")
            answer_key = str(item.get("answerKey", "")).strip().upper()
            if not (
                isinstance(choices, dict) and "label" in choices and "text" in choices
            ):
                skipped += 1
                continue
            labels = [str(label).strip().upper() for label in choices["label"]]
            if not 2 <= len(labels) <= len(ascii_uppercase) or answer_key not in labels:
                skipped += 1
                continue
            letters = ascii_uppercase[: len(labels)]
            correct_answer = letters[labels.index(answer_key)]
            formatted_choices = ", ".join(
                f"{letter}. {text}" for letter, text in zip(letters, choices["text"])
            )
            allowed = (
                f"{letters[0]} or {letters[1]}"
                if len(letters) == 2
                else ", ".join(letters[:-1]) + f", or {letters[-1]}"
            )

            full_prompt = (
                "Answer the following multiple-choice question.\n"
                f"Only respond with the letter ({allowed}) prefixed with "
                "'Answer:'. Do not explain your answer.\n\n"
                f"Question: {question}\n"
                + "Choices: "
                + formatted_choices.strip()
                + "\nAnswer:"
            )

            # Query model
            model_output, stats = query_model(
                full_prompt, model_key=model_id, current=total, client=model_client
            )
            tokens_per_second_total = add_token_speed(tokens_per_second_total, stats)
            tally.add(stats)

            # Gather results
            predicted = extract_mcq_letter(model_output, choices=letters)
            is_correct = predicted == correct_answer
            details.add(
                index=total,
                item_id=item.get("id"),
                question=question,
                prompt=full_prompt,
                expected=correct_answer,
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
        else ((tokens_per_second_total / total) if total > 0 else 0.0),
    }
