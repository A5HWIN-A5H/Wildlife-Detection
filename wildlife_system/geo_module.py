from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import pandas as pd


@dataclass
class GeoEstimate:
    estimated_location: str
    latitude: float
    longitude: float
    location_source: str


class GeoTaggedWildlifeLocationIntelligence:
    def __init__(self, default_dataset_path: Optional[str] = None) -> None:
        if default_dataset_path is None:
            project_root = Path(__file__).resolve().parent.parent
            default_dataset_path = str(project_root / "data" / "geotagged_wildlife_sample.csv")
        self.default_dataset_path = default_dataset_path

        self.habitat_fallback_map: Dict[str, Dict[str, float | str]] = {
            "forest": {"estimated_location": "Amazon Basin, South America", "latitude": -3.1190, "longitude": -60.0217},
            "desert": {"estimated_location": "Sahara Region, North Africa", "latitude": 23.4162, "longitude": 25.6628},
            "grassland": {"estimated_location": "Serengeti, Tanzania", "latitude": -2.3333, "longitude": 34.8333},
            "snow": {"estimated_location": "Siberia, Russia", "latitude": 61.5240, "longitude": 105.3188},
            "wetland": {"estimated_location": "Okavango Delta, Botswana", "latitude": -19.2817, "longitude": 22.8750},
            "mountain": {"estimated_location": "Himalayan Foothills, Nepal", "latitude": 28.3949, "longitude": 84.1240},
        }

    @staticmethod
    def _normalize_text(value: str) -> str:
        return value.strip().lower()

    def load_dataset(self, dataset_path: Optional[str] = None) -> pd.DataFrame:
        path = Path(dataset_path or self.default_dataset_path)

        if not path.exists():
            return pd.DataFrame(columns=["species", "habitat", "latitude", "longitude", "country_region"])

        df = pd.read_csv(path)
        required_columns = {"species", "latitude", "longitude", "country_region"}
        missing_columns = required_columns.difference(df.columns)
        if missing_columns:
            raise ValueError(f"Geo dataset is missing required columns: {sorted(missing_columns)}")

        if "habitat" not in df.columns:
            df["habitat"] = "unknown"

        df = df.dropna(subset=["species", "latitude", "longitude", "country_region"]).copy()
        df["species"] = df["species"].astype(str)
        df["habitat"] = df["habitat"].astype(str)
        df["country_region"] = df["country_region"].astype(str)
        return df

    def estimate_location(
        self,
        predicted_animal: str,
        predicted_habitat: str,
        scene_description: str,
        dataset_path: Optional[str] = None,
    ) -> GeoEstimate:
        animal_norm = self._normalize_text(predicted_animal)
        habitat_norm = self._normalize_text(predicted_habitat)
        scene_norm = self._normalize_text(scene_description)

        df = self.load_dataset(dataset_path)

        if not df.empty:
            work_df = df.copy()
            work_df["species_norm"] = work_df["species"].str.lower()
            work_df["habitat_norm"] = work_df["habitat"].str.lower()

            species_exact_df = work_df[work_df["species_norm"] == animal_norm].copy()
            species_partial_df = work_df[work_df["species_norm"].str.contains(animal_norm, na=False)].copy()

            if not species_exact_df.empty:
                candidate_df = species_exact_df
            elif not species_partial_df.empty:
                candidate_df = species_partial_df
            else:
                candidate_df = pd.DataFrame()

            if candidate_df.empty:
                fallback = self.habitat_fallback_map.get(
                    habitat_norm,
                    {"estimated_location": "Global Wildlife Belt (Estimated)", "latitude": 0.0, "longitude": 0.0},
                )
                return GeoEstimate(
                    estimated_location=str(fallback["estimated_location"]),
                    latitude=float(fallback["latitude"]),
                    longitude=float(fallback["longitude"]),
                    location_source="AI estimation (Habitat fallback)",
                )

            candidate_df["score"] = 0.0
            candidate_df.loc[candidate_df["species_norm"] == animal_norm, "score"] += 2.0
            candidate_df.loc[candidate_df["species_norm"].str.contains(animal_norm, na=False), "score"] += 0.5
            candidate_df.loc[candidate_df["habitat_norm"] == habitat_norm, "score"] += 1.0
            candidate_df.loc[candidate_df["habitat_norm"].str.contains(habitat_norm, na=False), "score"] += 0.25
            candidate_df.loc[
                candidate_df["habitat_norm"].apply(lambda text: text in scene_norm if text != "unknown" else False),
                "score",
            ] += 0.25

            matched_df = candidate_df[candidate_df["score"] > 0].sort_values("score", ascending=False).head(5)

            if not matched_df.empty:
                latitude = float(matched_df["latitude"].mean())
                longitude = float(matched_df["longitude"].mean())
                location_name = str(matched_df["country_region"].mode().iloc[0])
                return GeoEstimate(
                    estimated_location=location_name,
                    latitude=latitude,
                    longitude=longitude,
                    location_source="Dataset match",
                )

        fallback = self.habitat_fallback_map.get(
            habitat_norm,
            {"estimated_location": "Global Wildlife Belt (Estimated)", "latitude": 0.0, "longitude": 0.0},
        )
        return GeoEstimate(
            estimated_location=str(fallback["estimated_location"]),
            latitude=float(fallback["latitude"]),
            longitude=float(fallback["longitude"]),
            location_source="AI estimation (Habitat fallback)",
        )

    def append_prediction_to_history(
        self,
        report_data: Dict[str, object],
        history_csv_path: str,
    ) -> pd.DataFrame:
        row = {
            "timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "animal_name": report_data.get("animal_name", "unknown"),
            "confidence_score": float(report_data.get("confidence_score", 0.0)),
            "habitat": report_data.get("habitat", "unknown"),
            "estimated_location": report_data.get("estimated_location", "unknown"),
            "latitude": float(report_data.get("latitude", 0.0)),
            "longitude": float(report_data.get("longitude", 0.0)),
            "location_source": report_data.get("location_source", "unknown"),
        }

        history_path = Path(history_csv_path)
        history_path.parent.mkdir(parents=True, exist_ok=True)
        if history_path.exists():
            history_df = pd.read_csv(history_path)
            history_df = pd.concat([history_df, pd.DataFrame([row])], ignore_index=True)
        else:
            history_df = pd.DataFrame([row])

        history_df.to_csv(history_path, index=False)
        return history_df

    def build_interactive_map(
        self,
        predictions_df: pd.DataFrame,
        output_html_path: str,
        enable_heatmap: bool = False,
    ) -> None:
        import folium
        from folium.plugins import HeatMap, MarkerCluster

        if predictions_df.empty:
            raise ValueError("No predictions available for map plotting.")

        center_lat = float(predictions_df["latitude"].mean())
        center_lon = float(predictions_df["longitude"].mean())
        wildlife_map = folium.Map(location=[center_lat, center_lon], zoom_start=4, control_scale=True)

        marker_layer = MarkerCluster(name="Wildlife Predictions")

        for _, row in predictions_df.iterrows():
            popup_text = (
                f"Animal: {row['animal_name']}<br>"
                f"Habitat: {row['habitat']}<br>"
                f"Confidence: {float(row['confidence_score']):.4f}<br>"
                f"Location Source: {row['location_source']}"
            )
            folium.Marker(
                location=[float(row["latitude"]), float(row["longitude"])],
                popup=popup_text,
                tooltip=f"{row['animal_name']} @ {row['estimated_location']}",
            ).add_to(marker_layer)

        marker_layer.add_to(wildlife_map)

        if enable_heatmap:
            heat_data = [[float(row["latitude"]), float(row["longitude"]), float(row["confidence_score"])] for _, row in predictions_df.iterrows()]
            HeatMap(heat_data, name="Distribution Heatmap", radius=20, blur=15).add_to(wildlife_map)

        folium.LayerControl().add_to(wildlife_map)

        output_path = Path(output_html_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        wildlife_map.save(str(output_path))
