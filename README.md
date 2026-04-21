# Deep Learning Based Intelligent Wildlife Understanding System using Florence-2 and CLIP

## Deep Learning Concepts Covered

- CNN Feature Extraction
- Transfer Learning
- Vision Transformers
- Cross-Modal Learning
- Contrastive Learning (CLIP)
- Foundation Models (Florence-2)

## Project Structure

- `main.py`: CLI runner for full pipeline
- `wildlife_system/pipeline.py`: Modular implementation of all deep learning components
- `wildlife_system/geo_module.py`: Geo-tagged location matching and map generation
- `wildlife_system/__init__.py`: Package exports
- `data/geotagged_wildlife_sample.csv`: Offline sample geo-tagged wildlife dataset
- `requirements.txt`: Python dependencies

## Installation

```bash
pip install -r requirements.txt
```

## API Key / Token Setup

- This project now uses local model inference for both CLIP and Florence setup path.
- Florence is initialized using:

```python
from transformers import pipeline
pipe = pipeline("image-text-to-text", model="microsoft/Florence-2-large", trust_remote_code=True)
```

- No API key is required in project code for this local path.

If your input image is `.HEIC/.HEIF`, install HEIC support (already included in `requirements.txt`):

```bash
pip install pillow-heif
```

## Usage

### Option A: pass image path directly

```bash
python main.py --image /absolute/path/to/wildlife_image.jpg --output-dir outputs
```

### Option C: full geo-intelligence run with map and heatmap

```bash
python main.py \
  --image /absolute/path/to/wildlife_image.jpg \
  --geo-dataset data/geotagged_wildlife_sample.csv \
  --history-csv outputs/wildlife_predictions_history.csv \
  --map-output outputs/wildlife_locations_map.html \
  --enable-heatmap
```

### Option D: evaluation mode (terminal accuracy + confusion matrix)

Using labels inferred from filename (filename should contain class name like `tiger_001.jpg`):

```bash
python main.py \
  --eval-dir /absolute/path/to/eval_images \
  --eval-label-mode filename \
  --output-dir outputs
```

Using labels from CSV (`filename,label`):

```bash
python main.py \
  --eval-dir images \
  --eval-label-mode csv \
  --eval-labels-csv data/eval_labels_sample.csv \
  --output-dir outputs
```

### Option B: interactive image picker

```bash
python main.py --output-dir outputs
```
