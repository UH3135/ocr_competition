# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Korean OCR (Optical Character Recognition) testing framework that evaluates different OCR models (EasyOCR and PaddleOCR) using Character Error Rate (CER) metrics. The system uses a factory pattern for OCR model instantiation and supports testing with both HuggingFace datasets and local images.

## Development Commands

### Environment Setup
```bash
# Install dependencies using uv
uv sync
```

### Running the Application
```bash
# Run the main OCR testing program
uv run python main.py
```

### Configuration
The main OCR testing is controlled by variables in `main.py`:
- `model_type`: Choose between `"easyocr"` or `"paddle"`
- `use_huggingface`: `True` for HuggingFace dataset testing, `False` for local images
- `use_streaming`: `True` to download only needed samples (saves disk space), `False` to download entire dataset
- `num_samples`: Number of samples to test (or `None` for all). When `use_streaming=True`, only this many samples are downloaded

## Architecture

### Factory Pattern for OCR Models
The codebase uses a factory pattern to create OCR model instances:

- **OCRBase** (`ocr_base.py`): Abstract base class defining the OCR interface with two required methods:
  - `extract_text(base64_image: str) -> str`: Extracts text from base64-encoded images
  - `get_model_name() -> str`: Returns the model identifier

- **OCRFactory** (`ocr_factory.py`): Creates OCR instances based on model type
  - Supported models: `'easyocr'` and `'paddle'` (or `'paddleocr'`)
  - Each model requires different configuration dictionaries

- **Concrete Implementations**:
  - `EasyOCRModel` (`ocr_easyocr.py`): Wraps the EasyOCR library
  - `PaddleOCRModel` (`ocr_paddle.py`): Wraps the PaddleOCR library

### Data Loading Architecture
Dataset loading is handled through inheritance:

- **HuggingFaceDatasetLoader** (`dataset_loader.py`): Generic loader for any HuggingFace dataset
  - Supports both regular and **streaming modes**:
    - Regular mode: Downloads entire dataset to disk
    - Streaming mode (`streaming=True`): Downloads only requested samples on-the-fly (saves disk space)
  - Converts PIL images to base64 strings
  - Prepares test data in standardized format: `[{"image": base64_str, "ground_truth": text}, ...]`
  - In streaming mode, uses `.take(n)` to download exactly n samples
  - In regular mode, uses `.select()` for slicing

- **KoreanOCRDatasetLoader** (`dataset_loader.py`): Specialized loader for the `AbdullahRian/Korean.OCR.Img.text.pair` dataset
  - Inherits from HuggingFaceDatasetLoader
  - Pre-configured with correct column names for the Korean OCR dataset
  - Supports streaming mode to avoid downloading the entire large dataset

### Testing Framework
**OCRTester** (`main.py`): Main testing orchestrator
- `test_single()`: Tests a single image and returns CER metrics
- `test_batch()`: Tests multiple images and computes average CER
- Integrates with the metrics module for error calculation

### Metrics Calculation
**metrics.py**: Character Error Rate (CER) calculation
- Implements Levenshtein distance algorithm from scratch
- `calculate_cer()`: Returns simple CER value
- `calculate_cer_detailed()`: Returns CER plus detailed edit distance information

## Key Design Decisions

1. **Base64 Image Encoding**: All OCR models work with base64-encoded images to provide a uniform interface regardless of image source (file, HuggingFace dataset, etc.)

2. **Factory Pattern**: Allows easy addition of new OCR models by implementing the `OCRBase` interface and registering in `OCRFactory`

3. **Separation of Concerns**:
   - Dataset loading is separated from OCR processing
   - Metrics calculation is in its own module
   - Each OCR implementation is isolated

4. **Configuration Through Dictionaries**: Each OCR model accepts a config dictionary, allowing model-specific parameters without changing the interface

## Adding New OCR Models

To add a new OCR model:
1. Create a new file `ocr_yourmodel.py`
2. Implement a class inheriting from `OCRBase`
3. Implement `extract_text()` and `get_model_name()` methods
4. Register the model in `OCRFactory.create_ocr()` in `ocr_factory.py:11-35`
5. Add to the available models list in `OCRFactory.get_available_models()` in `ocr_factory.py:38-45`
