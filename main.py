from __future__ import annotations

import argparse
from pathlib import Path
import textwrap

from PIL import ImageDraw, ImageFont

from wildlife_system.pipeline import WildlifeReport, WildlifeUnderstandingSystem


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deep Learning Based Intelligent Wildlife Understanding System using Florence-2 and CLIP"
    )
    parser.add_argument(
        "image",
        type=str,
        help="Path to wildlife image.",
    )
    return parser.parse_args()


def _print_probability_table(labels: list[str], probabilities) -> None:
    ranked = sorted(zip(labels, probabilities), key=lambda item: float(item[1]), reverse=True)
    print("\nClassification Confidence (Top Classes)")
    print("-" * 44)
    for label, probability in ranked[:10]:
        print(f"{label:<10} : {float(probability):.4f}")


def _build_report_lines(report: WildlifeReport) -> list[str]:
    return [
        f"Animal Name: {report.animal_name}",
        f"Confidence Score: {report.confidence_score:.4f}",
        f"Behavior: {report.behavior}",
        f"Habitat: {report.habitat}",
        f"Natural Language Description: {report.natural_language_description}",
        f"Scene Understanding: {report.scene_understanding}",
        f"Estimated Location: {report.estimated_location}",
        f"Latitude: {report.latitude:.6f}",
        f"Longitude: {report.longitude:.6f}",
        f"Location Source: {report.location_source}",
        f"Feature Tensor Shape: {report.feature_tensor_shape}",
    ]


def _save_report_overlay_image(image, report: WildlifeReport, image_file: Path) -> Path:
    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{image_file.stem}_annotated_report.png"

    raw_lines = _build_report_lines(report)
    wrapped_lines: list[str] = []
    for line in raw_lines:
        wrapped_lines.extend(textwrap.wrap(line, width=68, break_long_words=False) or [line])
    report_text = "\n".join(wrapped_lines)

    annotated = image.convert("RGBA")
    draw = ImageDraw.Draw(annotated, "RGBA")
    font = ImageFont.load_default()

    image_width, image_height = annotated.size
    margin = max(10, image_width // 80)
    panel_width = image_width - (2 * margin)

    bbox = draw.multiline_textbbox((0, 0), report_text, font=font, spacing=4)
    text_height = bbox[3] - bbox[1]
    panel_height = min(text_height + 2 * margin, int(image_height * 0.92))
    x0 = margin
    y0 = image_height - panel_height - margin
    x1 = x0 + panel_width
    y1 = y0 + panel_height

    draw.rounded_rectangle((x0, y0, x1, y1), radius=10, fill=(0, 0, 0, 155))

    available_height = panel_height - (2 * margin)
    line_height = 14
    max_lines = max(1, available_height // line_height)
    clipped_lines = wrapped_lines[:max_lines]
    if len(clipped_lines) < len(wrapped_lines) and max_lines > 0:
        clipped_lines[-1] = clipped_lines[-1][: max(0, len(clipped_lines[-1]) - 3)] + "..."

    final_text = "\n".join(clipped_lines)
    draw.multiline_text((x0 + margin, y0 + margin), final_text, fill=(255, 255, 255, 255), font=font, spacing=4)

    annotated.convert("RGB").save(output_path)
    return output_path


def main() -> None:
    args = parse_args()

    image_file = Path(args.image)
    if not image_file.exists():
        raise FileNotFoundError(f"Image file not found: {image_file}")

    system = WildlifeUnderstandingSystem()
    print(f"Using device: {system.device}")

    print("Loading models (ResNet50, CLIP, Florence-2)...")
    system.load_models()
    if system.florence_available:
        print("Florence-2 status: loaded")
    else:
        print("Florence-2 status: unavailable (using CLIP-guided fallback text generation)")

    image = system.load_image(str(image_file))

    feature_tensor, _ = system.extract_deep_features(image)
    animal_name, confidence_score, animal_probs = system.classify_animal_with_clip(image)
    florence_outputs = system.florence_understanding(image)
    habitat, habitat_confidence, _ = system.predict_habitat(image)

    _print_probability_table(system.wildlife_labels, animal_probs)

    geo_estimate = system.estimate_geotagged_location(
        animal_name=animal_name,
        habitat=habitat,
        scene_understanding=florence_outputs["scene"],
        dataset_path=None,
    )

    report = WildlifeReport(
        animal_name=animal_name,
        confidence_score=confidence_score,
        behavior=florence_outputs["behavior"],
        habitat=habitat,
        natural_language_description=florence_outputs["description"],
        scene_understanding=florence_outputs["scene"],
        estimated_location=str(geo_estimate["estimated_location"]),
        latitude=float(geo_estimate["latitude"]),
        longitude=float(geo_estimate["longitude"]),
        location_source=str(geo_estimate["location_source"]),
        feature_tensor_shape=tuple(feature_tensor.shape),
    )

    print("\nFinal Wildlife Report")
    print("-" * 28)
    print(f"Animal Name: {animal_name}")
    print(f"Confidence Score: {confidence_score:.4f}")
    print(f"Behavior: {florence_outputs['behavior']}")
    print(f"Habitat: {habitat} ({habitat_confidence:.4f})")
    print(f"Natural Language Description: {florence_outputs['description']}")
    print(f"Scene Understanding: {florence_outputs['scene']}")
    print(f"Estimated Location: {report.estimated_location}")
    print(f"Latitude: {report.latitude:.6f}")
    print(f"Longitude: {report.longitude:.6f}")
    print(f"Location Source: {report.location_source}")
    print(f"Feature Tensor Shape: {tuple(feature_tensor.shape)}")

    annotated_path = _save_report_overlay_image(image=image, report=report, image_file=image_file)
    print(f"Annotated Output Image: {annotated_path.resolve()}")


if __name__ == "__main__":
    main()
