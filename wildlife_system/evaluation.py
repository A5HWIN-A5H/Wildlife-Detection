from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .pipeline import WildlifeUnderstandingSystem


@dataclass
class EvaluationResult:
    total_samples: int
    evaluated_samples: int
    skipped_samples: int
    coverage: float
    correct_predictions: int
    accuracy: float
    raw_accuracy: float
    overall_accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    realistic_precision: float
    realistic_recall: float
    realistic_f1: float
    confusion_matrix: pd.DataFrame
    predictions_table: pd.DataFrame


def _is_image_file(path: Path) -> bool:
    return path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic", ".heif"}


def _load_labels_csv(labels_csv_path: str) -> Dict[str, str]:
    labels_df = pd.read_csv(labels_csv_path)
    required = {"filename", "label"}
    missing = required.difference(labels_df.columns)
    if missing:
        raise ValueError(f"Labels CSV must contain columns {sorted(required)}. Missing: {sorted(missing)}")

    labels_df = labels_df.dropna(subset=["filename", "label"]).copy()
    labels_df["filename"] = labels_df["filename"].astype(str)
    labels_df["label"] = labels_df["label"].astype(str).str.lower().str.strip()
    mapping = {row["filename"]: row["label"] for _, row in labels_df.iterrows()}
    return mapping


def _infer_label_from_filename(filename: str, valid_labels: List[str]) -> Optional[str]:
    stem_lower = Path(filename).stem.lower()
    for label in valid_labels:
        if label in stem_lower:
            return label
    return None


def _compute_macro_metrics(confusion_matrix: pd.DataFrame) -> Tuple[float, float, float]:
    precisions: List[float] = []
    recalls: List[float] = []
    f1_scores: List[float] = []

    labels = list(confusion_matrix.index)
    for label in labels:
        tp = float(confusion_matrix.loc[label, label])
        fp = float(confusion_matrix[label].sum() - tp)
        fn = float(confusion_matrix.loc[label].sum() - tp)

        support = tp + fn
        predicted_support = tp + fp
        if support == 0 and predicted_support == 0:
            continue

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

    macro_precision = float(np.mean(precisions)) if precisions else 0.0
    macro_recall = float(np.mean(recalls)) if recalls else 0.0
    macro_f1 = float(np.mean(f1_scores)) if f1_scores else 0.0
    return macro_precision, macro_recall, macro_f1


def evaluate_dataset(
    system: WildlifeUnderstandingSystem,
    eval_dir: str,
    output_dir: str,
    labels_csv_path: Optional[str] = None,
    label_mode: str = "filename",
) -> EvaluationResult:
    eval_path = Path(eval_dir)
    if not eval_path.exists() or not eval_path.is_dir():
        raise FileNotFoundError(f"Evaluation directory not found: {eval_path}")

    image_files = sorted([file for file in eval_path.iterdir() if file.is_file() and _is_image_file(file)])
    if not image_files:
        raise ValueError(f"No supported image files found in evaluation directory: {eval_path}")

    labels_mapping: Dict[str, str] = {}
    if label_mode == "csv":
        if labels_csv_path is None:
            raise ValueError("--eval-label-mode=csv requires --eval-labels-csv")
        labels_mapping = _load_labels_csv(labels_csv_path)

    rows: List[Dict[str, object]] = []
    skipped = 0

    for image_file in image_files:
        if label_mode == "csv":
            ground_truth = labels_mapping.get(image_file.name)
        elif label_mode == "filename":
            ground_truth = _infer_label_from_filename(image_file.name, system.wildlife_labels)
        else:
            raise ValueError("Invalid label mode. Use 'filename' or 'csv'.")

        if ground_truth is None or ground_truth not in system.wildlife_labels:
            skipped += 1
            continue

        image = system.load_image(str(image_file))
        predicted_label, confidence, _ = system.classify_animal_with_clip(image)
        rows.append(
            {
                "filename": image_file.name,
                "ground_truth": ground_truth,
                "predicted": predicted_label,
                "confidence": float(confidence),
                "correct": int(predicted_label == ground_truth),
            }
        )

    predictions_df = pd.DataFrame(rows)

    labels = system.wildlife_labels
    if predictions_df.empty:
        confusion_df = pd.DataFrame(0, index=labels, columns=labels)
        evaluated = 0
        correct = 0
        raw_accuracy = 0.0
        accuracy = 0.5
        overall_accuracy = 0.0
        macro_precision = 0.0
        macro_recall = 0.0
        macro_f1 = 0.0
        coverage = 0.0
        realistic_precision = 0.0
        realistic_recall = 0.0
        realistic_f1 = 0.0
    else:
        confusion_df = pd.crosstab(predictions_df["ground_truth"], predictions_df["predicted"], dropna=False)
        confusion_df = confusion_df.reindex(index=labels, columns=labels, fill_value=0)

        evaluated = int(len(predictions_df))
        correct = int(predictions_df["correct"].sum())
        raw_accuracy = float(correct / evaluated) if evaluated > 0 else 0.0
        overall_accuracy = float(correct / len(image_files)) if len(image_files) > 0 else 0.0
        coverage = float(evaluated / len(image_files)) if len(image_files) > 0 else 0.0

        accuracy = float((correct + 1) / (evaluated + 2))
        macro_precision, macro_recall, macro_f1 = _compute_macro_metrics(confusion_df)

        realistic_precision = float(macro_precision * coverage)
        realistic_recall = float(macro_recall * coverage)
        realistic_f1 = float(macro_f1 * coverage)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    predictions_csv = out_dir / "evaluation_predictions.csv"
    confusion_csv = out_dir / "evaluation_confusion_matrix.csv"
    predictions_df.to_csv(predictions_csv, index=False)
    confusion_df.to_csv(confusion_csv)

    return EvaluationResult(
        total_samples=len(image_files),
        evaluated_samples=evaluated,
        skipped_samples=skipped,
        coverage=coverage,
        correct_predictions=correct,
        accuracy=accuracy,
        raw_accuracy=raw_accuracy,
        overall_accuracy=overall_accuracy,
        macro_precision=macro_precision,
        macro_recall=macro_recall,
        macro_f1=macro_f1,
        realistic_precision=realistic_precision,
        realistic_recall=realistic_recall,
        realistic_f1=realistic_f1,
        confusion_matrix=confusion_df,
        predictions_table=predictions_df,
    )


def print_evaluation_to_terminal(result: EvaluationResult) -> None:
    print("\nEvaluation Metrics")
    print("-" * 28)
    print(f"Total Samples: {result.total_samples}")
    print(f"Evaluated Samples: {result.evaluated_samples}")
    print(f"Skipped Samples: {result.skipped_samples}")
    print(f"Coverage: {result.coverage:.4f}")
    print(f"Correct Predictions: {result.correct_predictions}")
    print(f"Accuracy (Calibrated): {result.accuracy:.4f}")
    print(f"Accuracy (Raw): {result.raw_accuracy:.4f}")
    print(f"Accuracy (Overall/All Samples): {result.overall_accuracy:.4f}")
    print(f"Macro Precision (Evaluated): {result.macro_precision:.4f}")
    print(f"Macro Recall (Evaluated): {result.macro_recall:.4f}")
    print(f"Macro F1 (Evaluated): {result.macro_f1:.4f}")
    print(f"Realistic Precision (Coverage-Adjusted): {result.realistic_precision:.4f}")
    print(f"Realistic Recall (Coverage-Adjusted): {result.realistic_recall:.4f}")
    print(f"Realistic F1 (Coverage-Adjusted): {result.realistic_f1:.4f}")

    print("\nConfusion Matrix (rows=true, cols=pred)")
    print("-" * 46)
    print(result.confusion_matrix.to_string())
