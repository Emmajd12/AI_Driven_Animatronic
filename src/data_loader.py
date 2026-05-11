import json
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split


REQUIRED_DATASET_COLUMNS = {"input_text", "category", "response_id"}
REQUIRED_KEY_COLUMNS = {"response_id", "response"}


def load_dataset(dataset_path: Path, key_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    dataset = pd.read_csv(dataset_path)
    key = pd.read_csv(key_path)

    # Drop empty spreadsheet-style columns such as "Unnamed: 3"
    dataset = dataset.loc[:, ~dataset.columns.str.contains(r"^Unnamed")]

    missing_dataset = REQUIRED_DATASET_COLUMNS - set(dataset.columns)
    missing_key = REQUIRED_KEY_COLUMNS - set(key.columns)

    if missing_dataset:
        raise ValueError(f"dataset2.csv is missing columns: {sorted(missing_dataset)}")
    if missing_key:
        raise ValueError(f"dataset2_key.csv is missing columns: {sorted(missing_key)}")

    dataset = dataset[["input_text", "category", "response_id"]].copy()
    key = key[["response_id", "response"]].copy()

    dataset["input_text"] = dataset["input_text"].astype(str).fillna("")
    dataset["category"] = dataset["category"].astype(str).str.strip().fillna("other")
    dataset["response_id"] = dataset["response_id"].astype(int)
    key["response_id"] = key["response_id"].astype(int)
    key["response"] = key["response"].astype(str).fillna("")

    # Ensure every response_id in dataset exists in the key file
    dataset_ids = set(dataset["response_id"].unique())
    key_ids = set(key["response_id"].unique())
    missing_key_ids = dataset_ids - key_ids
    if missing_key_ids:
        raise ValueError(
            "The key file is missing response_id values used by the dataset: "
            f"{sorted(missing_key_ids)}"
        )

    return dataset, key


def split_dataset(
    dataset: pd.DataFrame,
    test_size: float,
    random_state: int
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Stratify by response_id because the final task must predict response choices.
    """
    train_df, test_df = train_test_split(
        dataset,
        test_size=test_size,
        random_state=random_state,
        stratify=dataset["response_id"]
    )

    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def save_split_info(train_df: pd.DataFrame, test_df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    split_info: Dict[str, int] = {
        "train_size": int(len(train_df)),
        "test_size": int(len(test_df)),
    }

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(split_info, file, indent=2)
