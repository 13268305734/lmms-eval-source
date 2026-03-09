#!/usr/bin/env python3
"""
Extract wrong samples from evaluation results and upload to Hugging Face.

This script:
1. Reads evaluation JSONL files (samples_*.jsonl)
2. Identifies wrong samples (true_false=0 or exact_match=0)
3. Loads corresponding samples from original datasets
4. Creates new datasets with wrong samples and uploads to Hugging Face

Usage Examples:
    # Extract wrong samples from seephys evaluation
    python extract_wrong_samples.py \
        /iopsstor/scratch/cscs/zjin/terry/EXPS/PhysThinker_3b/gspo__human1114_38k_ro4_n4/global_step_300/logs/actor__huggingface/20251230_112252_samples_seephys.jsonl \
        --task seephys \
        --output-repo Quinn777/seephys_wrong

    # Extract wrong samples from phyx_mini_mc evaluation
    python extract_wrong_samples.py \
        /iopsstor/scratch/cscs/zjin/terry/EXPS/PhysThinker_3b/gspo__human1114_38k_ro4_n4/global_step_300/logs/actor__huggingface/20251230_112252_samples_phyx_mini_mc.jsonl \
        --task phyx_mini_mc \
        --output-repo Quinn777/phyx_mini_mc_wrong

    # Extract wrong samples from phyx_mini_oe evaluation
    python extract_wrong_samples.py \
        /iopsstor/scratch/cscs/zjin/terry/EXPS/PhysThinker_3b/gspo__human1114_38k_ro4_n4/global_step_300/logs/actor__huggingface/20251230_112252_samples_phyx_mini_oe.jsonl \
        --task phyx_mini_oe \
        --output-repo Quinn777/phyx_mini_oe_wrong
        
    # Extract wrong samples from olympiadbench evaluation
    python extract_wrong_samples.py \
        /iopsstor/scratch/cscs/zjin/terry/EXPS/PhysThinker_8b/gspo__human1114_38k_ro4__maxlen8192/global_step_600/logs/actor__huggingface/20260104_210619_samples_olympiadbench_physics_zh_no_proof.jsonl \
        --task olympiadbench_physics_zh_no_proof \
        --output-repo Quinn777/olympiadbench_zh_wrong

    # Extract wrong samples from olympiadbench evaluation
    python extract_wrong_samples.py \
        /iopsstor/scratch/cscs/zjin/terry/EXPS/PhysThinker_3b/gspo__human1114_38k_ro4_n4/global_step_300/logs/actor__huggingface/20251230_112252_samples_olympiadbench_physics_en_no_proof.jsonl \
        --task olympiadbench_physics_en_no_proof \
        --output-repo Quinn777/olympiadbench_en_wrong


Environment Variables:
    HF_TOKEN or HUGGING_FACE_HUB_TOKEN: Hugging Face authentication token
    HF_USERNAME: Default username for output repository (if --output-repo not provided)
"""

import argparse
import base64
import io
import json
import os
from pathlib import Path
from typing import Dict, List, Any, Optional, Union

import datasets
from datasets import Dataset, Features, Image, Value, Sequence
from loguru import logger
from huggingface_hub import login, HfApi
from PIL import Image as PILImage


# Task configurations
TASK_CONFIGS = {
    "seephys": {
        "dataset_path": "Quinn777/SeePhys_units",
        "dataset_name": None,
        "dataset_kwargs": {"token": True},
        "test_split": "train",
        "eval_field": "eval_results",
        "correctness_field": "true_false",
        "index_field": "index",
        "output_name": "seephys_wrong",
    },
    "phyx_mini_mc": {
        "dataset_path": "Quinn777/PhyX-Modified",
        "dataset_name": "data_for_llms_eval",
        "dataset_kwargs": {"token": True},
        "test_split": "phyx_mini_mc",
        "eval_field": "eval_results",
        "correctness_field": "true_false",
        "index_field": "index",
        "output_name": "phyx_mini_mc_wrong",
    },
    "phyx_mini_oe": {
        "dataset_path": "Quinn777/PhyX-Modified",
        "dataset_name": "data_for_llms_eval",
        "dataset_kwargs": {"token": True},
        "test_split": "phyx_mini_oe",
        "eval_field": "eval_results",
        "correctness_field": "true_false",
        "index_field": "index",
        "output_name": "phyx_mini_oe_wrong",
    },
    "olympiadbench_physics_en_no_proof": {
        "dataset_path": "Quinn777/OlympiadBench-Modified",
        "dataset_name": "physics_en_no_proof",
        "dataset_kwargs": {"token": True},
        "test_split": "test",
        "eval_field": None,  # exact_match is at root level
        "correctness_field": "exact_match",
        "index_field": "doc_id",  # In JSONL, this is doc_id; in original dataset, it's "id"
        "dataset_index_field": "id",  # Field name in the original dataset
        "output_name": "olympiadbench_physics_en_no_proof_wrong",
    },
    "olympiadbench_physics_zh_no_proof": {
        "dataset_path": "Quinn777/OlympiadBench-Modified",
        "dataset_name": "physics_zh_no_proof",
        "dataset_kwargs": {"token": True},
        "test_split": "test",
        "eval_field": None,  # exact_match is at root level
        "correctness_field": "exact_match",
        "index_field": "doc_id",  # In JSONL, this is doc_id; in original dataset, it's "id"
        "dataset_index_field": "id",  # Field name in the original dataset
        "output_name": "olympiadbench_physics_zh_no_proof_wrong",
    },
}


def load_jsonl(file_path: Path) -> List[Dict[str, Any]]:
    """Load JSONL file and return list of dictionaries."""
    samples = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def find_wrong_samples(
    samples: List[Dict[str, Any]],
    task_config: Dict[str, Any]
) -> Dict[Any, str]:
    """
    Find indices of wrong samples and their model responses.
    
    Returns:
        Dictionary mapping index/doc_id to model response (filtered_resps)
    """
    wrong_samples_dict = {}
    eval_field = task_config["eval_field"]  # None
    correctness_field = task_config["correctness_field"]  # exact_match
    index_field = task_config["index_field"]  # doc_id

    for sample in samples:
        # Get correctness value
        if eval_field:
            # For seephys and phyx, correctness is in eval_results.true_false
            correctness = sample.get(eval_field, {}).get(correctness_field, 1)
        else:
            # For olympiadbench, exact_match is at root level
            correctness = sample.get(correctness_field, 1)
        # Check if wrong (0 means wrong, 1 means correct)
        if correctness == 0:
            # Get index/doc_id
            if eval_field:
                eval_data = sample.get(eval_field, {})
                index = eval_data.get(index_field) if isinstance(eval_data, dict) else None
            else:
                # For olympiadbench, try doc_id first, then fallback to id
                # Use explicit check instead of 'or' to handle 0 values correctly
                index = sample.get(index_field)
                if index is None:
                    index = sample.get("id")
            
            # Check if index is not None (0 is a valid index, so we need explicit None check)
            # Also check if index_field is in sample keys for better debugging
            if index is not None:
                # Get model response - prefer filtered_resps, fallback to resps
                filtered_resps = sample.get("filtered_resps")
                if filtered_resps is not None:
                    # filtered_resps can be a list or a string
                    if isinstance(filtered_resps, list):
                        # If it's a list, take the first element
                        if len(filtered_resps) > 0:
                            model_response = filtered_resps[0]
                        else:
                            model_response = ""
                    else:
                        # If it's already a string, use it directly
                        model_response = filtered_resps
                else:
                    # If filtered_resps not available, try resps
                    resps = sample.get("resps", [])
                    if resps and len(resps) > 0:
                        # resps is usually a list, take the first element
                        if isinstance(resps[0], list):
                            model_response = resps[0][0] if resps[0] else ""
                        else:
                            model_response = resps[0]
                    else:
                        model_response = ""
                
                # Convert to string if not already
                if not isinstance(model_response, str):
                    model_response = str(model_response)
                
                wrong_samples_dict[index] = model_response
              
            else:
                # Debug: show what we actually got
                if eval_field:
                    eval_data = sample.get(eval_field, {})
                    logger.warning(
                        f"Could not find {index_field} in {eval_field}. "
                        f"Sample keys: {list(sample.keys())}, "
                        f"{eval_field} keys: {list(eval_data.keys()) if isinstance(eval_data, dict) else 'N/A'}, "
                        f"{eval_field} value: {eval_data}"
                    )
                else:
                    logger.warning(
                        f"Could not find {index_field} in sample. "
                        f"Sample keys: {list(sample.keys())}, "
                        f"{index_field} value: {sample.get(index_field)}, "
                        f"'id' value: {sample.get('id')}"
                    )
    
    logger.info(f"Found {len(wrong_samples_dict)} wrong samples out of {len(samples)} total samples")
    return wrong_samples_dict


def load_original_dataset(task_config: Dict[str, Any], hf_token: Optional[str] = None) -> datasets.Dataset:
    """Load original dataset from Hugging Face."""
    dataset_path = task_config["dataset_path"]
    dataset_name = task_config.get("dataset_name")
    dataset_kwargs = task_config["dataset_kwargs"].copy()
    test_split = task_config["test_split"]
    
    # Handle token
    if dataset_kwargs.get("token") is True:
        if hf_token:
            dataset_kwargs["token"] = hf_token
        else:
            dataset_kwargs["token"] = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
            if not dataset_kwargs["token"]:
                logger.warning("No HF token found. Dataset may fail to load if it requires authentication.")
    
    logger.info(f"Loading dataset: {dataset_path} (name: {dataset_name}, split: {test_split})")
    
    if dataset_name:
        dataset = datasets.load_dataset(
            dataset_path,
            name=dataset_name,
            split=test_split,
            **dataset_kwargs
        )
    else:
        dataset = datasets.load_dataset(
            dataset_path,
            split=test_split,
            **dataset_kwargs
        )
    
    logger.info(f"Loaded {len(dataset)} samples from original dataset")
    return dataset


def decode_base64_to_image(base64_string: str) -> PILImage.Image:
    """Decode base64 string to PIL Image."""
    try:
        image_data = base64.b64decode(base64_string)
        image = PILImage.open(io.BytesIO(image_data)).convert("RGB")
        return image
    except Exception as e:
        logger.error(f"Failed to decode base64 image: {e}")
        # Return a blank image as fallback
        return PILImage.new("RGB", (224, 224), color="white")


def convert_bytes_to_pil_image(bytes_data: Union[List[int], bytes, bytearray, str]) -> PILImage.Image:
    """
    Convert bytes data (list, bytes, or base64 string) to PIL Image.
    
    Args:
        bytes_data: Can be a list of integers, bytes object, or base64 string
    
    Returns:
        PIL Image object
    """
    try:
        if isinstance(bytes_data, list):
            # Convert list of integers to bytes
            bytes_obj = bytes(bytes_data)
        elif isinstance(bytes_data, (bytes, bytearray)):
            bytes_obj = bytes(bytes_data)
        else:
            # Try to decode as base64 string
            bytes_obj = base64.b64decode(bytes_data)
        
        # Decode bytes to PIL Image
        return PILImage.open(io.BytesIO(bytes_obj)).convert("RGB")
    except Exception as e:
        logger.error(f"Failed to convert bytes to PIL Image: {e}")
        raise


def convert_image_to_pil_list(image_field: Any) -> List[PILImage.Image]:
    """
    Convert any image format to a list of PIL Images.
    
    Handles:
    - str (base64 string, file path, or URL)
    - dict with "bytes" field (list of ints, bytes object, or base64 string)
    - PILImage.Image
    - list of any of the above
    
    Returns:
        List of PIL Images (always returns PIL Image objects, never dicts or strings)
    """
    if image_field is None:
        return []
    
    if isinstance(image_field, str):
        # Base64 string or file path
        try:
            # Try to decode as base64 first
            pil_image = decode_base64_to_image(image_field)
            return [pil_image]
        except Exception as e:
            logger.warning(f"Failed to decode string as base64: {e}")
            # If it's not base64, might be a file path - but we'll return empty for now
            return []
    
    elif isinstance(image_field, dict):
        # Dict format - could be {"bytes": ...} or other dict formats
        if "bytes" in image_field:
            try:
                pil_image = convert_bytes_to_pil_image(image_field["bytes"])
                return [pil_image]
            except Exception as e:
                logger.warning(f"Failed to convert dict bytes to PIL Image: {e}")
                return []
        else:
            # Dict without bytes field - might be serialized Image format
            logger.warning(f"Dict image without 'bytes' field: {list(image_field.keys())}")
            return []
    
    elif isinstance(image_field, PILImage.Image):
        # Already a PIL Image - make sure it's RGB
        if image_field.mode != "RGB":
            image_field = image_field.convert("RGB")
        return [image_field]
    
    elif isinstance(image_field, list):
        # List of images - convert each element
        converted_list = []
        for idx, img in enumerate(image_field):
            if img is None:
                continue
            elif isinstance(img, str):
                # Base64 string in list
                try:
                    pil_image = decode_base64_to_image(img)
                    converted_list.append(pil_image)
                except Exception as e:
                    logger.warning(f"Failed to convert string image at index {idx}: {e}")
            elif isinstance(img, dict):
                # Dict in list
                if "bytes" in img:
                    try:
                        pil_image = convert_bytes_to_pil_image(img["bytes"])
                        converted_list.append(pil_image)
                    except Exception as e:
                        logger.warning(f"Failed to convert dict image at index {idx}: {e}")
                else:
                    logger.warning(f"Dict image at index {idx} without 'bytes' field: {list(img.keys())}")
            elif isinstance(img, PILImage.Image):
                # Already PIL Image - ensure RGB mode
                if img.mode != "RGB":
                    img = img.convert("RGB")
                converted_list.append(img)
            else:
                logger.warning(f"Unknown image format in list at index {idx}: {type(img)}")
        
        return converted_list
    
    else:
        # Unknown format
        logger.warning(f"Unknown image format: {type(image_field)}, returning empty list")
        return []


def rebuild_dataset_with_image_features(dataset: Dataset) -> Dataset:
    """
    Rebuild dataset with Sequence[Image] feature type for image column.
    
    This function processes ALL samples in the dataset, not just the first one.
    It checks a sample to determine the format, then applies the conversion to all.
    
    Args:
        dataset: Dataset that may contain image column
    
    Returns:
        Dataset with proper image features
    """
    if "image" not in dataset.column_names or len(dataset) == 0:
        return dataset
    
    # Check first sample to determine format (but we'll process all samples)
    sample_image = dataset[0].get("image")
    logger.info(f"Sample image type (from first sample): {type(sample_image)}")
    
    # Ensure all images are lists (process ALL samples, not just first)
    if not isinstance(sample_image, list):
        if isinstance(sample_image, PILImage.Image):
            # Wrap single PIL Image in list for ALL samples
            def wrap_single_image(example):
                if "image" in example and isinstance(example["image"], PILImage.Image):
                    example["image"] = [example["image"]]
                return example
            dataset = dataset.map(wrap_single_image)
            logger.info("Wrapped single PIL Images in lists for all samples")
            # Update sample_image after wrapping
            sample_image = dataset[0].get("image")
        else:
            logger.warning(f"Image field is in unexpected format: {type(sample_image)}")
            return dataset
    
    # Verify that all samples have images as lists (check a few samples)
    num_samples_to_check = min(10, len(dataset))
    all_valid = True
    for i in range(num_samples_to_check):
        img = dataset[i].get("image")
        if not isinstance(img, list):
            logger.warning(f"Sample {i} has non-list image: {type(img)}")
            all_valid = False
            break
        if len(img) > 0 and not isinstance(img[0], PILImage.Image):
            logger.warning(f"Sample {i} has non-PIL image in list: {type(img[0])}")
            all_valid = False
            break
    
    if not all_valid:
        logger.warning("Not all samples have valid PIL Image lists, skipping feature rebuild")
        return dataset
    
    # Check if list contains PIL Images (from first sample, but we verified above)
    if len(sample_image) > 0 and isinstance(sample_image[0], PILImage.Image):
        # Use cast_column instead of rebuilding dataset to preserve PIL Images
        # This is the key: cast_column preserves PIL Image objects, while from_list may serialize them
        logger.info(f"Casting 'image' column to Sequence[Image] feature for {len(dataset)} samples...")
        try:
            dataset = dataset.cast_column("image", Sequence(Image()))
            logger.info("Successfully cast 'image' column to Sequence[Image] feature type")
            
            # Verify a few samples after cast
            for i in range(min(3, len(dataset))):
                verify_image = dataset[i].get("image")
                logger.info(f"Sample {i} after cast - image type: {type(verify_image)}, "
                           f"image[0] type: {type(verify_image[0]) if isinstance(verify_image, list) and len(verify_image) > 0 else 'N/A'}")
        except Exception as e:
            logger.error(f"Failed to cast image column: {e}")
            logger.error(f"Error details: {type(e).__name__}: {str(e)}")
            import traceback
            logger.error(f"Traceback:\n{traceback.format_exc()}")
            # If cast fails, try rebuilding with from_dict (but this may serialize)
            logger.warning("Cast failed, trying alternative method...")
            try:
                # Alternative: use cast on entire features dict
                current_features = dataset.features.copy()
                current_features["image"] = Sequence(Image())
                dataset = dataset.cast(current_features)
                logger.info("Successfully cast dataset with Sequence[Image] feature type")
            except Exception as e2:
                logger.error(f"Alternative cast also failed: {e2}")
                logger.warning("Continuing without feature casting - images may not display correctly")
    else:
        logger.warning(f"Image list contains non-PIL objects: {type(sample_image[0]) if len(sample_image) > 0 else 'empty'}")
    
    return dataset


def extract_wrong_samples_from_dataset(
    dataset: datasets.Dataset,
    wrong_samples_dict: Dict[int, str],
    index_field: str,
    dataset_index_field: Optional[str] = None,
    task_name: Optional[str] = None
) -> datasets.Dataset:
    """
    Extract wrong samples from dataset based on indices and add model responses.
    
    Args:
        dataset: Original dataset
        wrong_samples_dict: Dictionary mapping index/doc_id to model response
        index_field: Field name for index in JSONL
        dataset_index_field: Field name for index in original dataset
    
    Returns:
        Dataset with wrong samples and added 'model_response' column
    """
    # Use dataset_index_field if provided, otherwise use index_field
    actual_index_field = dataset_index_field if dataset_index_field else index_field
    
    # For olympiadbench: doc_id in JSONL is position index, need to map to actual id in dataset
    if dataset_index_field and index_field != dataset_index_field:
        # doc_id is position index (0, 1, 2...), need to map to actual id in dataset
        logger.info(f"Mapping {index_field} (position index) to {dataset_index_field} (actual id) in dataset")
        
        # Create mapping: position -> actual id
        position_to_id_map = {}
        for i, example in enumerate(dataset):
            actual_id = example.get(actual_index_field)
            if actual_id is not None:
                position_to_id_map[i] = actual_id
        
        # Convert wrong_samples_dict keys from doc_id (position) to id (actual id)
        converted_wrong_samples_dict = {}
        for doc_id, model_response in wrong_samples_dict.items():
            if doc_id in position_to_id_map:
                actual_id = position_to_id_map[doc_id]
                converted_wrong_samples_dict[actual_id] = model_response
            else:
                logger.warning(f"doc_id {doc_id} out of range (dataset has {len(dataset)} samples)")
        
        wrong_samples_dict = converted_wrong_samples_dict
        logger.info(f"Converted {len(converted_wrong_samples_dict)} indices from {index_field} to {dataset_index_field}")
    
    # Create a set for faster lookup
    wrong_indices_set = set(wrong_samples_dict.keys())
    
    # Convert index types if needed
    if len(dataset) > 0 and wrong_indices_set:
        sample_dataset_idx = dataset[0].get(actual_index_field)
        sample_jsonl_idx = next(iter(wrong_indices_set))
        
        if sample_dataset_idx is not None and type(sample_dataset_idx) != type(sample_jsonl_idx):
            logger.info(f"Converting index types from {type(sample_jsonl_idx)} to {type(sample_dataset_idx)}")
            convert_fn = str if isinstance(sample_dataset_idx, str) else (int if isinstance(sample_dataset_idx, int) else lambda x: x)
            wrong_indices_set = {convert_fn(idx) if idx is not None else idx for idx in wrong_indices_set}
    
    # Filter dataset
    def filter_fn(example):
        idx = example.get(actual_index_field)
        return idx in wrong_indices_set if idx is not None else False
    
    wrong_samples = dataset.filter(filter_fn)
    
    logger.info(f"Extracted {len(wrong_samples)} wrong samples from dataset")
    
    # Verify we got the right number
    if len(wrong_samples) != len(wrong_samples_dict):
        logger.warning(
            f"Mismatch: Expected {len(wrong_samples_dict)} wrong samples, "
            f"but got {len(wrong_samples)}. Some indices may not exist in the dataset."
        )
        # Show some missing indices for debugging
        found_indices = set(example.get(actual_index_field) for example in wrong_samples)
        missing_indices = wrong_indices_set - found_indices
        if missing_indices:
            logger.warning(f"Missing indices (first 10): {list(missing_indices)[:10]}")
            # Show what indices actually exist in dataset
            all_dataset_indices = set(example.get(actual_index_field) for example in dataset)
            logger.info(f"Total unique indices in dataset: {len(all_dataset_indices)}")
            logger.info(f"Sample dataset indices (first 10): {list(all_dataset_indices)[:10]}")
            logger.info(f"Sample missing indices (first 10): {list(missing_indices)[:10]}")
            
            # Check if there's a pattern (e.g., dataset uses 0-based, JSONL uses 1-based)
            if all_dataset_indices and missing_indices:
                dataset_min = min(all_dataset_indices) if all_dataset_indices else None
                dataset_max = max(all_dataset_indices) if all_dataset_indices else None
                missing_min = min(missing_indices) if missing_indices else None
                missing_max = max(missing_indices) if missing_indices else None
                logger.info(f"Dataset index range: [{dataset_min}, {dataset_max}]")
                logger.info(f"Missing index range: [{missing_min}, {missing_max}]")
    
    # Process examples: add model_response and convert images
    # CRITICAL: Remove image column first, then add it back to prevent auto-serialization
    # When image column has string features, datasets will serialize PIL Images to dict
    image_column_present = "image" in wrong_samples.column_names
    
    if image_column_present:
        # Step 1: Convert images and store in temporary column, then remove original
        def convert_image_to_temp(example):
            idx = example.get(actual_index_field)
            if "image" in example:
                try:
                    image_data = example["image"]
                    pil_images = convert_image_to_pil_list(image_data)
                    # Store in temporary column
                    example["_converted_image"] = pil_images
                    # Verify it's actually PIL Images
                    if isinstance(pil_images, list) and len(pil_images) > 0:
                        if not isinstance(pil_images[0], PILImage.Image):
                            logger.error(f"Conversion failed for index {idx}: got {type(pil_images[0])} instead of PIL Image")
                except Exception as e:
                    logger.warning(f"Failed to convert image for index {idx}: {e}")
                    example["_converted_image"] = []
            return example
        
        # Convert images to temporary column
        wrong_samples = wrong_samples.map(convert_image_to_temp)
        
        # Step 2: Remove original image column (this clears the string feature type)
        wrong_samples = wrong_samples.remove_columns(["image"])
        
        # Step 3: Rename temporary column back to image and add model_response
        def process_example(example):
            idx = example.get(actual_index_field)
            model_response = wrong_samples_dict.get(idx, "")
            example["model_response"] = model_response
            
            # Move converted image from temp column to image column
            if "_converted_image" in example:
                example["image"] = example.pop("_converted_image")
            
            return example
        
        wrong_samples = wrong_samples.map(process_example)
    else:
        # No image column, just add model_response
        def process_example(example):
            idx = example.get(actual_index_field)
            model_response = wrong_samples_dict.get(idx, "")
            example["model_response"] = model_response
            return example
        
        wrong_samples = wrong_samples.map(process_example)
    
    # Verify images are PIL Images after conversion (before feature casting)
    if "image" in wrong_samples.column_names and len(wrong_samples) > 0:
        logger.info("Verifying image conversion...")
        for i in range(min(3, len(wrong_samples))):
            img = wrong_samples[i].get("image")
            logger.info(f"Sample {i} after map - image type: {type(img)}, "
                       f"image[0] type: {type(img[0]) if isinstance(img, list) and len(img) > 0 else 'N/A'}")
            if isinstance(img, list) and len(img) > 0:
                if not isinstance(img[0], PILImage.Image):
                    logger.warning(f"Sample {i} image[0] is not PIL Image: {type(img[0])}")
    
    # Rebuild dataset with proper image features
    try:
        wrong_samples = rebuild_dataset_with_image_features(wrong_samples)
    except Exception as e:
        logger.error(f"Failed to rebuild dataset with Image features: {e}")
        logger.error(f"Error details: {type(e).__name__}: {str(e)}")
        import traceback
        logger.error(f"Traceback:\n{traceback.format_exc()}")
        logger.warning("Continuing without image feature rebuilding - images may not display correctly")
    
    # Reorder columns to put model_response first
    columns = wrong_samples.column_names
    if "model_response" in columns:
        # Move model_response to the front
        new_column_order = ["model_response"] + [col for col in columns if col != "model_response"]
        wrong_samples = wrong_samples.select_columns(new_column_order)
        logger.info("Added 'model_response' column as the first column")
    
    return wrong_samples


def upload_to_hub(
    dataset: datasets.Dataset,
    repo_id: str,
    split: str = "train",
    hf_token: Optional[str] = None,
    private: bool = False
):
    """Upload dataset to Hugging Face Hub."""
    logger.info(f"Uploading dataset to {repo_id} (split: {split})")
    
    # Login if token provided
    if hf_token:
        login(token=hf_token)
    
    # Create repo if it doesn't exist
    api = HfApi()
    try:
        api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
        logger.info(f"Repository {repo_id} created or already exists")
    except Exception as e:
        logger.warning(f"Could not create repository (may already exist): {e}")
    
    # Upload dataset
    try:
        dataset.push_to_hub(repo_id=repo_id, split=split, token=hf_token)
        logger.info(f"Successfully uploaded dataset to {repo_id}")
    except Exception as e:
        logger.error(f"Failed to upload dataset: {e}")
        raise


def main():
    parser = argparse.ArgumentParser(
        description="Extract wrong samples from evaluation results and upload to Hugging Face"
    )
    parser.add_argument(
        "jsonl_file",
        type=Path,
        help="Path to the evaluation JSONL file (e.g., samples_seephys.jsonl)"
    )
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=list(TASK_CONFIGS.keys()),
        help="Task name (seephys, phyx_mini_mc, phyx_mini_oe, olympiadbench_physics_en_no_proof, olympiadbench_physics_zh_no_proof)"
    )
    parser.add_argument(
        "--output-repo",
        type=str,
        help="Output Hugging Face repository ID (e.g., username/dataset_name). "
             "If not provided, uses default from task config."
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        help="Hugging Face token. If not provided, uses HF_TOKEN or HUGGING_FACE_HUB_TOKEN env var."
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Make the uploaded dataset private"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Don't upload, just show what would be done"
    )
    
    args = parser.parse_args()
    
    # Get task config
    task_config = TASK_CONFIGS[args.task]
    
    # Get HF token
    hf_token = args.hf_token or os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if not hf_token:
        logger.warning("No Hugging Face token provided. Some datasets may require authentication.")
    
    # Load JSONL file
    logger.info(f"Loading evaluation results from {args.jsonl_file}")
    samples = load_jsonl(args.jsonl_file)
    logger.info(f"Loaded {len(samples)} samples from JSONL file")
    
    # Find wrong samples and their responses
    wrong_samples_dict = find_wrong_samples(samples, task_config)
    
    if not wrong_samples_dict:
        logger.warning("No wrong samples found. Nothing to do.")
        return
    
    # Load original dataset
    original_dataset = load_original_dataset(task_config, hf_token=hf_token)
    
    # Extract wrong samples and add model responses
    index_field = task_config["index_field"]
    dataset_index_field = task_config.get("dataset_index_field")
    wrong_dataset = extract_wrong_samples_from_dataset(
        original_dataset,
        wrong_samples_dict,
        index_field,
        dataset_index_field=dataset_index_field,
        # dataset_index_field=None if 'olympiad' in args.task else dataset_index_field,
        task_name=args.task
    )
    
    # Determine output repo
    output_repo = args.output_repo
    if not output_repo:
        # Use default from config
        output_name = task_config["output_name"]
        # Try to infer username from HF token or use a default
        username = os.getenv("HF_USERNAME", "your-username")
        output_repo = f"{username}/{output_name}"
        logger.info(f"Using default output repository: {output_repo}")
    
    if args.dry_run:
        logger.info("DRY RUN MODE - Would upload:")
        logger.info(f"  Repository: {output_repo}")
        logger.info(f"  Split: train")
        logger.info(f"  Number of samples: {len(wrong_dataset)}")
        logger.info(f"  Features: {wrong_dataset.features}")
        logger.info(f"  Columns: {wrong_dataset.column_names}")
        # Show first sample as example
        if len(wrong_dataset) > 0:
            logger.info(f"  Example first column (model_response): {wrong_dataset[0].get('model_response', 'N/A')[:100]}...")
        return
    
    # Upload to Hugging Face
    upload_to_hub(
        wrong_dataset,
        output_repo,
        split="train",
        hf_token=hf_token,
        private=args.private
    )
    
    logger.info("Done!")


if __name__ == "__main__":
    main()
