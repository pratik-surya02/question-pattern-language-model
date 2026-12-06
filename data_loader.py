
import pandas as pd
import os


def load_qqp():
    # Get the project directory
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # Dataset paths
    train_path = os.path.join(
        base_dir, "data", "train-00000-of-00001.parquet"
    )

    validation_path = os.path.join(
        base_dir, "data", "validation-00000-of-00001.parquet"
    )

    print("Loading QQP datasets...")

    # Read Parquet files
    train_df = pd.read_parquet(train_path)
    validation_df = pd.read_parquet(validation_path)

    print("Training dataset loaded:", len(train_df))
    print("Validation dataset loaded:", len(validation_df))

    # Extract questions from both columns
    train_questions = (
        train_df["question1"].dropna().tolist()
        + train_df["question2"].dropna().tolist()
    )

    validation_questions = (
        validation_df["question1"].dropna().tolist()
        + validation_df["question2"].dropna().tolist()
    )

    # Remove empty questions
    train_questions = [
        q for q in train_questions if str(q).strip()
    ]

    validation_questions = [
        q for q in validation_questions if str(q).strip()
    ]

    print("Training questions:", len(train_questions))
    print("Validation questions:", len(validation_questions))

    return train_questions, validation_questions

if __name__ == "__main__":
    train_questions, validation_questions = load_qqp()

    print("\nSample training question:")
    print(train_questions[0])

    print("\nSample validation question:")
    print(validation_questions[0])