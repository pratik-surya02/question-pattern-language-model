
import os
import csv
import random
import time
import gc

from data_loader import load_qqp
from preprocessing import prepare_questions
from ngram_model import NGramLanguageModel
from evaluation import evaluate_models
from question_explorer import run_question_pattern_explorer
from visualization import generate_all_charts


# ==========================================
# CONFIGURATION
# ==========================================

MAX_TRAIN_QUESTIONS = 100000
MAX_VALIDATION_QUESTIONS = 10000

RANDOM_SEED = 42

NGRAM_VALUES = [1, 2, 3]

MIN_WORD_FREQUENCY = 2


# ==========================================
# GET RESULTS DIRECTORY
# ==========================================

def get_results_dir():

    base_dir = os.path.dirname(
        os.path.abspath(__file__)
    )

    results_dir = os.path.join(
        base_dir,
        "results"
    )

    os.makedirs(results_dir, exist_ok=True)

    return results_dir


# ==========================================
# SAVE EVALUATION RESULTS
# ==========================================

def save_results(results, training_count, validation_count):

    results_dir = get_results_dir()

    csv_path = os.path.join(
        results_dir,
        "evaluation_results.csv"
    )

    txt_path = os.path.join(
        results_dir,
        "evaluation_summary.txt"
    )

    # Save CSV results
    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Model",
            "Perplexity",
            "Next Word Accuracy (%)"
        ])

        for model_name, values in results.items():

            writer.writerow([
                model_name,
                round(values["perplexity"], 4),
                round(values["accuracy"] * 100, 2)
            ])

    # Save text summary
    with open(
        txt_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "QUESTION PATTERN LANGUAGE MODEL EVALUATION\n"
        )

        file.write("=" * 50 + "\n\n")

        file.write(
            "Dataset: GLUE Quora Question Pairs (QQP)\n"
        )

        file.write(
            f"Training questions: {training_count}\n"
        )

        file.write(
            f"Validation questions: {validation_count}\n"
        )

        file.write(
            f"Random seed: {RANDOM_SEED}\n"
        )

        file.write(
            f"Minimum word frequency: {MIN_WORD_FREQUENCY}\n"
        )

        file.write(
            "Smoothing method: Laplace (Add-One)\n"
        )

        file.write(
            f"N-gram models: {NGRAM_VALUES}\n\n"
        )

        for model_name, values in results.items():

            file.write(f"Model: {model_name}\n")

            file.write(
                f"Perplexity: {values['perplexity']:.4f}\n"
            )

            file.write(
                f"Next-word accuracy: "
                f"{values['accuracy'] * 100:.2f}%\n\n"
            )

    print("\nEvaluation results saved successfully.")

    print("CSV file:", csv_path)
    print("Summary file:", txt_path)


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():

    start_time = time.time()

    print("=" * 55)
    print("QUESTION PATTERN LANGUAGE MODEL")
    print("UNIGRAM, BIGRAM AND TRIGRAM")
    print("=" * 55)

    # --------------------------------------
    # STEP 1: LOAD DATASET
    # --------------------------------------

    print("\nSTEP 1: LOADING QQP DATASET")
    print("-" * 55)

    train_questions, validation_questions = load_qqp()

    print("\nDataset loaded successfully.")

    print(
        "Available training questions:",
        len(train_questions)
    )

    print(
        "Available validation questions:",
        len(validation_questions)
    )

    if not train_questions or not validation_questions:
        raise ValueError(
            "Training or validation dataset is empty."
        )

    # --------------------------------------
    # STEP 2: SELECT DATASET SAMPLES
    # --------------------------------------

    print("\nSTEP 2: SELECTING DATASET SAMPLES")
    print("-" * 55)

    random_generator = random.Random(RANDOM_SEED)

    selected_train_questions = random_generator.sample(
        train_questions,
        min(
            MAX_TRAIN_QUESTIONS,
            len(train_questions)
        )
    )

    selected_validation_questions = random_generator.sample(
        validation_questions,
        min(
            MAX_VALIDATION_QUESTIONS,
            len(validation_questions)
        )
    )

    print(
        "Selected training questions:",
        len(selected_train_questions)
    )

    print(
        "Selected validation questions:",
        len(selected_validation_questions)
    )

    # Keep dataset sizes for the charts
    dataset_counts = {
        "train_available": len(train_questions),
        "validation_available": len(validation_questions),
        "train_selected": len(selected_train_questions),
        "validation_selected": len(selected_validation_questions)
    }

    # Release unused original question lists
    del train_questions
    del validation_questions

    gc.collect()

    # --------------------------------------
    # STEP 3: PREPROCESS DATA
    # --------------------------------------

    print("\nSTEP 3: PREPROCESSING QUESTIONS")
    print("-" * 55)

    train_sentences = prepare_questions(
        selected_train_questions
    )

    validation_sentences = prepare_questions(
        selected_validation_questions
    )

    del selected_train_questions
    del selected_validation_questions

    gc.collect()

    print("\nPreprocessing completed.")

    print(
        "Training sentences:",
        len(train_sentences)
    )

    print(
        "Validation sentences:",
        len(validation_sentences)
    )

    if not train_sentences or not validation_sentences:
        raise ValueError(
            "No valid sentences found after preprocessing."
        )

    print("\nSample processed question:")
    print(train_sentences[0])

    # --------------------------------------
    # STEP 4: TRAIN N-GRAM MODELS
    # --------------------------------------

    print("\nSTEP 4: TRAINING N-GRAM MODELS")
    print("-" * 55)

    models = {}

    for n in NGRAM_VALUES:

        print("\n" + "=" * 40)
        print(f"TRAINING {n}-GRAM MODEL")
        print("=" * 40)

        model = NGramLanguageModel(n)

        model.min_frequency = MIN_WORD_FREQUENCY

        model.train(train_sentences)

        models[n] = model

        print(
            f"\n{n}-gram model training completed."
        )

    # --------------------------------------
    # STEP 5: EVALUATE MODELS
    # --------------------------------------

    print("\nSTEP 5: EVALUATING MODELS")
    print("-" * 55)

    results = evaluate_models(
        models,
        validation_sentences
    )

    # --------------------------------------
    # STEP 6: SAVE EVALUATION RESULTS
    # --------------------------------------

    print("\nSTEP 6: SAVING EVALUATION RESULTS")
    print("-" * 55)

    save_results(
        results,
        len(train_sentences),
        len(validation_sentences)
    )

    # Record experiment time before interactive input
    core_execution_time = time.time() - start_time

    results_dir = get_results_dir()

    # --------------------------------------
    # STEP 7: GENERATE CHARTS
    # --------------------------------------

    print("\nSTEP 7: GENERATING RESULT CHARTS")
    print("-" * 55)

    generate_all_charts(
        models,
        results,
        train_sentences,
        dataset_counts,
        results_dir
    )

    # --------------------------------------
    # STEP 8: QUESTION PATTERN EXPLORER
    # --------------------------------------

    print("\nSTEP 8: QUESTION PATTERN EXPLORER")
    print("-" * 55)

    run_question_pattern_explorer(
        models,
        train_sentences,
        results_dir
    )

    # --------------------------------------
    # FINAL SUMMARY
    # --------------------------------------

    print("\n" + "=" * 55)
    print("EXPERIMENT COMPLETED SUCCESSFULLY")
    print("=" * 55)

    print("\nModels trained:")
    print("1. Unigram")
    print("2. Bigram")
    print("3. Trigram")

    print(
        "\nTraining questions:",
        len(train_sentences)
    )

    print(
        "Validation questions:",
        len(validation_sentences)
    )

    print(
        "\nCore experiment execution time:",
        round(core_execution_time / 60, 2),
        "minutes"
    )

    print("\nCheck the results folder for:")

    print("- evaluation_results.csv")
    print("- evaluation_summary.txt")
    print("- question_patterns.csv")
    print("- smoothing_demo.txt")
    print("- charts/ (12 result charts)")

    print("\nAll tasks completed successfully!")


# ==========================================
# PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
