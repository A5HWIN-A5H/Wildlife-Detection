from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import ResNet50_Weights, resnet50

from .geo_module import GeoTaggedWildlifeLocationIntelligence


@dataclass
class WildlifeReport:
    animal_name: str
    confidence_score: float
    behavior: str
    habitat: str
    natural_language_description: str
    scene_understanding: str
    estimated_location: str
    latitude: float
    longitude: float
    location_source: str
    feature_tensor_shape: Tuple[int, ...]


class WildlifeUnderstandingSystem:
    def __init__(self, device: Optional[str] = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.wildlife_labels: List[str] = [
            "tiger",
            "lion",
            "elephant",
            "leopard",
            "deer",
            "bear",
            "wolf",
            "fox",
            "zebra",
            "giraffe",
        ]

        self.habitat_labels: List[str] = ["forest", "desert", "grassland", "snow", "wetland", "mountain"]

        self.resnet_preprocess = None
        self.resnet_feature_extractor = None
        self.clip_model = None
        self.clip_preprocess = None
        self.florence_processor = None
        self.florence_model = None
        self.florence_available = False
        self.florence_error_message = ""
        self.geo_module = GeoTaggedWildlifeLocationIntelligence()

    def load_models(self) -> None:

        resnet_weights = ResNet50_Weights.DEFAULT
        resnet_model = resnet50(weights=resnet_weights)
        self.resnet_feature_extractor = nn.Sequential(*list(resnet_model.children())[:-1]).to(self.device)
        self.resnet_feature_extractor.eval()
        self.resnet_preprocess = resnet_weights.transforms()


        import clip

        self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=self.device)
        self.clip_model.eval()


        from transformers import AutoModelForCausalLM, AutoProcessor

        florence_id = "microsoft/Florence-2-large"
        try:
            self.florence_processor = AutoProcessor.from_pretrained(
                florence_id,
                trust_remote_code=True,
            )
            self.florence_model = AutoModelForCausalLM.from_pretrained(
                florence_id,
                trust_remote_code=True,
                torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
            ).to(self.device)
            self.florence_model.eval()
            self.florence_available = True
            self.florence_error_message = ""
        except Exception as exc:
            self.florence_processor = None
            self.florence_model = None
            self.florence_available = False
            self.florence_error_message = str(exc)
            print("[Warning] Florence-2 could not be loaded. Falling back to CLIP-guided text generation.")
            print(f"[Warning] Florence load error: {self.florence_error_message}")

    def load_image(self, image_path: str) -> Image.Image:

        try:
            image = Image.open(image_path).convert("RGB")
            return image
        except Exception as exc:
            suffix = Path(image_path).suffix.lower()
            if suffix in {".heic", ".heif"}:
                try:
                    import pillow_heif

                    pillow_heif.register_heif_opener()
                    image = Image.open(image_path).convert("RGB")
                    return image
                except Exception:
                    raise RuntimeError(
                        "HEIC/HEIF image support is not available. Install pillow-heif: pip install pillow-heif"
                    ) from exc
            raise

    def extract_deep_features(self, image: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.resnet_preprocess is None or self.resnet_feature_extractor is None:
            raise RuntimeError("ResNet50 is not loaded. Call load_models() first.")

        model_input = self.resnet_preprocess(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            feature_tensor = self.resnet_feature_extractor(model_input)

        feature_vector = feature_tensor.view(feature_tensor.size(0), -1)
        return feature_tensor, feature_vector

    def classify_animal_with_clip(self, image: Image.Image) -> Tuple[str, float, np.ndarray]:
        if self.clip_model is None or self.clip_preprocess is None:
            raise RuntimeError("CLIP is not loaded. Call load_models() first.")

        import clip

        prompt_templates = [
            "a wildlife photo of a {}",
            "a clear image of a {} in nature",
            "a close-up photo of a {}",
            "a camera trap image of a {}",
            "a wild {} in its habitat",
        ]

        image_tensor = self.clip_preprocess(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            image_features = self.clip_model.encode_image(image_tensor)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            class_feature_list: List[torch.Tensor] = []
            for label in self.wildlife_labels:
                prompts = [template.format(label) for template in prompt_templates]
                text_tokens = clip.tokenize(prompts).to(self.device)
                prompt_features = self.clip_model.encode_text(text_tokens)
                prompt_features = prompt_features / prompt_features.norm(dim=-1, keepdim=True)
                class_feature = prompt_features.mean(dim=0)
                class_feature = class_feature / class_feature.norm(dim=-1, keepdim=True)
                class_feature_list.append(class_feature)

            text_features = torch.stack(class_feature_list, dim=0)
            similarity_logits = 100.0 * image_features @ text_features.T
            probabilities = similarity_logits.softmax(dim=-1).squeeze(0)

        predicted_idx = int(torch.argmax(probabilities).item())
        confidence = float(probabilities[predicted_idx].item())

        predicted_animal = self.wildlife_labels[predicted_idx]

        return predicted_animal, confidence, probabilities.detach().cpu().numpy()

    def _florence_generate(self, prompt: str, image: Image.Image, max_new_tokens: int = 128) -> str:
        if self.florence_processor is None or self.florence_model is None:
            raise RuntimeError("Florence-2 is not loaded. Call load_models() first.")

        inputs = self.florence_processor(text=prompt, images=image, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        model_dtype = next(self.florence_model.parameters()).dtype
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(model_dtype)

        try:
            with torch.no_grad():
                generated_ids = self.florence_model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=max_new_tokens,
                    num_beams=3,
                    do_sample=False,
                )

            decoded = self.florence_processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
            parsed = self.florence_processor.post_process_generation(
                decoded,
                task=prompt,
                image_size=image.size,
            )
            if isinstance(parsed, dict) and prompt in parsed:
                return str(parsed[prompt])
            return str(parsed)
        except Exception as exc:
            return f"Florence generation unavailable ({exc})"

    def _fallback_understanding(self, image: Image.Image) -> Dict[str, str]:
        animal_name, confidence_score, animal_probs = self.classify_animal_with_clip(image)
        habitat, habitat_confidence, habitat_probs = self.predict_habitat(image)

        top3_idx = np.argsort(animal_probs)[::-1][:3]
        top3_animals = [(self.wildlife_labels[idx], float(animal_probs[idx])) for idx in top3_idx]
        top3_animals_text = ", ".join([f"{label} ({score:.2f})" for label, score in top3_animals])

        top2_habitat_idx = np.argsort(habitat_probs)[::-1][:2]
        top2_habitats = [(self.habitat_labels[idx], float(habitat_probs[idx])) for idx in top2_habitat_idx]
        top2_habitats_text = ", ".join([f"{label} ({score:.2f})" for label, score in top2_habitats])

        description = (
            f"The image likely contains a {animal_name} with confidence {confidence_score:.2f}. "
            f"Alternative animal hypotheses include {top3_animals_text}."
        )
        behavior = (
            f"The detected {animal_name} appears in a natural setting and may be engaged in routine wildlife behavior "
            f"such as movement, observation, or foraging."
        )
        scene = (
            f"Scene context indicates a probable {habitat} environment with confidence {habitat_confidence:.2f}. "
            f"Secondary habitat candidates are {top2_habitats_text}."
        )

        return {
            "description": description,
            "behavior": behavior,
            "scene": scene,
        }

    def florence_understanding(self, image: Image.Image) -> Dict[str, str]:
        if not self.florence_available:
            return self._fallback_understanding(image)

        description = self._florence_generate("<DETAILED_CAPTION>", image)

        behavior = self._florence_generate("<MORE_DETAILED_CAPTION>", image)

        scene = self._florence_generate("<CAPTION>", image)

        return {
            "description": description,
            "behavior": behavior,
            "scene": scene,
        }

    def predict_habitat(self, image: Image.Image) -> Tuple[str, float, np.ndarray]:
        if self.clip_model is None or self.clip_preprocess is None:
            raise RuntimeError("CLIP is not loaded. Call load_models() first.")

        import clip

        habitat_prompts = [f"a wildlife photo in {habitat} habitat" for habitat in self.habitat_labels]
        text_tokens = clip.tokenize(habitat_prompts).to(self.device)
        image_tensor = self.clip_preprocess(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            image_features = self.clip_model.encode_image(image_tensor)
            text_features = self.clip_model.encode_text(text_tokens)

            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            logits = 100.0 * image_features @ text_features.T
            probabilities = logits.softmax(dim=-1).squeeze(0)

        habitat_idx = int(torch.argmax(probabilities).item())
        habitat = self.habitat_labels[habitat_idx]
        confidence = float(probabilities[habitat_idx].item())

        return habitat, confidence, probabilities.detach().cpu().numpy()

    def estimate_geotagged_location(
        self,
        animal_name: str,
        habitat: str,
        scene_understanding: str,
        dataset_path: Optional[str] = None,
    ) -> Dict[str, object]:
        estimate = self.geo_module.estimate_location(
            predicted_animal=animal_name,
            predicted_habitat=habitat,
            scene_description=scene_understanding,
            dataset_path=dataset_path,
        )
        return {
            "estimated_location": estimate.estimated_location,
            "latitude": estimate.latitude,
            "longitude": estimate.longitude,
            "location_source": estimate.location_source,
        }

    def update_location_history_and_map(
        self,
        report: WildlifeReport,
        history_csv_path: str,
        map_output_path: str,
        enable_heatmap: bool = False,
    ) -> None:
        report_data = asdict(report)
        history_df = self.geo_module.append_prediction_to_history(report_data=report_data, history_csv_path=history_csv_path)
        self.geo_module.build_interactive_map(
            predictions_df=history_df,
            output_html_path=map_output_path,
            enable_heatmap=enable_heatmap,
        )

    def plot_classification_probabilities(
        self,
        probabilities: np.ndarray,
        labels: List[str],
        output_path: Optional[str] = None,
    ) -> None:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(12, 5))
        plt.bar(labels, probabilities, color="seagreen")
        plt.title("CLIP Zero-Shot Prediction Confidence")
        plt.xlabel("Class")
        plt.ylabel("Probability")
        plt.xticks(rotation=30)
        plt.ylim(0, 1)
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150)

        plt.show()

    def run_full_pipeline(self, image_path: str, geo_dataset_path: Optional[str] = None) -> WildlifeReport:
        image = self.load_image(image_path)

        feature_tensor, _ = self.extract_deep_features(image)

        animal_name, confidence_score, _ = self.classify_animal_with_clip(image)

        florence_outputs = self.florence_understanding(image)

        habitat, _, _ = self.predict_habitat(image)

        geo_estimate = self.estimate_geotagged_location(
            animal_name=animal_name,
            habitat=habitat,
            scene_understanding=florence_outputs["scene"],
            dataset_path=geo_dataset_path,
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
        return report


def save_report(report: WildlifeReport, output_dir: str) -> None:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report_json_path = out_dir / "wildlife_report.json"
    with report_json_path.open("w", encoding="utf-8") as file:
        json.dump(asdict(report), file, indent=2)

    report_text_path = out_dir / "wildlife_report.txt"
    with report_text_path.open("w", encoding="utf-8") as file:
        file.write("Wildlife Understanding Report\n")
        file.write("=" * 32 + "\n")
        file.write(f"Animal Name: {report.animal_name}\n")
        file.write(f"Confidence Score: {report.confidence_score:.4f}\n")
        file.write(f"Behavior: {report.behavior}\n")
        file.write(f"Habitat: {report.habitat}\n")
        file.write(f"Natural Language Description: {report.natural_language_description}\n")
        file.write(f"Scene Understanding: {report.scene_understanding}\n")
        file.write(f"Estimated Location: {report.estimated_location}\n")
        file.write(f"Latitude: {report.latitude:.6f}\n")
        file.write(f"Longitude: {report.longitude:.6f}\n")
        file.write(f"Location Source: {report.location_source}\n")
        file.write(f"Feature Tensor Shape: {report.feature_tensor_shape}\n")
