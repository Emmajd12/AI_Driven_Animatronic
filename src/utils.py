from pathlib import Path
from typing import Dict, Any
import json


def pretty_print_metrics(metrics: Dict[str, Any]) -> None:
    for key, value in metrics.items():
        if isinstance(value, dict):
            print(f"\n{key}")
            print("-" * len(key))
            for metric_name, metric_value in value.items():
                if isinstance(metric_value, float):
                    print(f"{metric_name}: {metric_value:.4f}")
                else:
                    print(f"{metric_name}: {metric_value}")
        else:
            if isinstance(value, float):
                print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")


def read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)
