#!/usr/bin/env python3
"""
Minimal text regression trainer based on autotrain's text regression module.
Supports YAML configuration and local training only.
"""

import argparse
import yaml
import logging
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Union, List
import os
import wandb
import copy
from datasets import load_dataset, load_from_disk
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)
from torch import nn
from torch.nn import MSELoss, CrossEntropyLoss, BCEWithLogitsLoss
from torch.nn.functional import softmax
import torch
from transformers.trainer_callback import PrinterCallback

import numpy as np

# from autotrain.trainers.text_regression import utils
from autotrain.trainers.text_regression.dataset import TextRegressionDataset
from autotrain.trainers.text_classification.dataset import TextClassificationDataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class TextRegressionConfig:
    """Configuration for text regression training"""
    # Model and data
    base_model: str
    project_name: str
    data_path: Union[str, List[str]]  # Support single path or list of paths
    output_dir: str 
    validation_path: Optional[Union[str, List[str]]] = None  # Separate validation files
    train_split: str = "train"
    valid_split: Optional[str] = None
    
    # Dataset limits
    limit_train_size: Optional[int] = None  # Limit training dataset size
    limit_val_size: Optional[int] = None    # Limit validation dataset size
    
    # Column mapping
    text_column: str = "text"
    target_column: str = "target"
    
    # Training parameters
    max_seq_length: int = 512
    max_grad_norm: float = 1.0
    epochs: int = 3
    batch_size: int = 8
    lr: float = 2e-5
    optimizer: str = "adamw_torch"
    scheduler: str = "linear"
    gradient_accumulation: int = 1
    mixed_precision: str = "fp16"  # fp16, bf16, or none
    warmup_ratio: float = 0.1
    dataloader_pin_memory: bool = False
    use_liger_kernel: bool = False
    task: str = "text_regression" # text_regression or text_classification
    
    # Evaluation and checkpointing
    eval_strategy: str = "steps"
    eval_steps: int = 500
    checkpointing_steps: int = 500
    save_total_limit: int = 2
    early_stopping_patience: int = 3
    early_stopping_threshold: float = 0.001
    resume_from_checkpoint: bool = False
    metric_for_best_model: str = "eval_auroc"  # e.g., "eval_loss", "eval_f1", "eval_accuracy"
    greater_is_better: bool = True  # True for metrics like f1/accuracy, False for loss
    
    # FSDP configuration
    use_fsdp: bool = False
    fsdp_min_num_params: int = 100000000  # 100M params
    
    # Logging
    logging_steps: int = 10
    log: str = "none"  # wandb, tensorboard, or none
    
    report_to: str = "wandb"
    wandb_project: str = None
    wandb_run_name: str = None
    wandb_tags: List[str] = None
    wandb_notes: str = None
    wandb_group: str = None
    
    
import os

import numpy as np
from sklearn import metrics




def accuracy_score(labels, predictions):
    labels_binary = (labels == 1.0)
    predictions_binary = (predictions >= 0.5)
    return metrics.accuracy_score(labels_binary, predictions_binary)


def single_column_regression_metrics(pred):
    raw_predictions, labels = pred
    
    threshold = 0.50
    
    # Convert to binary based on threshold
    labels_binary = (labels == 1.0).astype(int)
    predictions_binary = (raw_predictions >= threshold).astype(int)
    
    def safe_compute(metric_func, *args, default=-999):
        """
        Safely compute a metric, returning default value if computation fails.
        Args are passed directly to metric_func.
        """
        try:
            return float(metric_func(*args))
        except Exception:
            return default
    
    # Regression metrics - use original labels and predictions
    pred_dict = {
        "mse": safe_compute(metrics.mean_squared_error, labels, raw_predictions),
        "mae": safe_compute(metrics.mean_absolute_error, labels, raw_predictions),
        "r2": safe_compute(metrics.r2_score, labels, raw_predictions),
        "rmse": safe_compute(lambda l, p: np.sqrt(metrics.mean_squared_error(l, p)), labels, raw_predictions),
        "explained_variance": safe_compute(metrics.explained_variance_score, labels, raw_predictions),
        
        # Binary metrics - use binary versions directly
        "accuracy": safe_compute(metrics.accuracy_score, labels_binary, predictions_binary),
        
        # F1 - needs at least one positive label
        "f1": safe_compute(metrics.f1_score, labels_binary, predictions_binary, default=0.0) 
              if labels_binary.sum() > 0 else 0.0,
        
        # Precision - needs at least one positive prediction
        "precision": safe_compute(metrics.precision_score, labels_binary, predictions_binary, default=0.0) 
                     if predictions_binary.sum() > 0 else 0.0,
        
        # Recall - needs at least one positive label
        "recall": safe_compute(metrics.recall_score, labels_binary, predictions_binary, default=0.0) 
                  if labels_binary.sum() > 0 else 0.0,
        
        # AUROC - needs both classes present in labels, uses raw predictions not binary
        "auroc": safe_compute(metrics.roc_auc_score, labels_binary, raw_predictions, default=0.0) 
                 if len(np.unique(labels_binary)) > 1 else 0.0,
    }
    
    return pred_dict


def single_column_classification_metrics(pred):
    raw_predictions, labels = pred
    
    probs = softmax(torch.tensor(raw_predictions), dim=1)
    positive_probs = probs[:, 1]
    
    predictions_binary = (positive_probs >= 0.5).to(torch.int32)
    
    # to numpy
    predictions_binary = predictions_binary.numpy()
    positive_probs = positive_probs.numpy()
    
    
    def safe_compute(metric_func, *args, default=-999):
        """
        Safely compute a metric, returning default value if computation fails.
        Args are passed directly to metric_func.
        """
        try:
            return float(metric_func(*args))
        except Exception:
            return default
        
    pred_dict = {
        "accuracy": safe_compute(metrics.accuracy_score, labels, predictions_binary),
        "f1": safe_compute(metrics.f1_score, labels, predictions_binary, default=0.0) if labels.sum() > 0 else 0.0,
        "precision": safe_compute(metrics.precision_score, labels, predictions_binary, default=0.0) if predictions_binary.sum() > 0 else 0.0,
        "recall": safe_compute(metrics.recall_score, labels, predictions_binary, default=0.0) if labels.sum() > 0 else 0.0,
        "auroc": safe_compute(metrics.roc_auc_score, labels, positive_probs, default=0.0) if len(np.unique(labels)) > 1 else 0.0,
    }
    
    return pred_dict




def load_config(config_path: str) -> TextRegressionConfig:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    # Flatten nested structure if needed
    if 'data' in config_dict:
        data_config = config_dict.pop('data')
        config_dict.update(data_config)
        
        # Handle column mapping
        if 'column_mapping' in config_dict:
            column_mapping = config_dict.pop('column_mapping')
            config_dict['text_column'] = column_mapping.get('text_column', 'text')
            config_dict['target_column'] = column_mapping.get('target_column', 'target')
        
        # Map 'path' to 'data_path' for compatibility
        if 'path' in config_dict:
            config_dict['data_path'] = config_dict.pop('path')
    
    if 'params' in config_dict:
        params_config = config_dict.pop('params')
        config_dict.update(params_config)
    
    # Get valid field names from TextRegressionConfig
    import inspect
    valid_fields = set(inspect.signature(TextRegressionConfig).parameters.keys())
    
    # Filter config_dict to only include valid fields
    filtered_config = {k: v for k, v in config_dict.items() if k in valid_fields}
    
    # Type conversion for numeric fields
    numeric_int_fields = {
        'max_seq_length', 'epochs', 'batch_size', 'gradient_accumulation', 
        'eval_steps', 'checkpointing_steps', 'save_total_limit', 
        'early_stopping_patience', 'logging_steps', 'fsdp_min_num_params',
        'limit_train_size', 'limit_val_size'
    }
    
    numeric_float_fields = {
        'lr', 'warmup_ratio', 'early_stopping_threshold'
    }
    
    # Convert numeric fields to proper types
    for field in numeric_int_fields:
        if field in filtered_config and filtered_config[field] is not None:
            try:
                filtered_config[field] = int(filtered_config[field])
            except (ValueError, TypeError):
                logger.warning(f"Could not convert {field}={filtered_config[field]} to int")
    
    for field in numeric_float_fields:
        if field in filtered_config and filtered_config[field] is not None:
            try:
                filtered_config[field] = float(filtered_config[field])
            except (ValueError, TypeError):
                logger.warning(f"Could not convert {field}={filtered_config[field]} to float")
    
    # Log any fields that were filtered out for debugging
    filtered_out = set(config_dict.keys()) - valid_fields
    if filtered_out:
        logger.info(f"Ignoring unsupported config fields: {filtered_out}")
    
    return TextRegressionConfig(**filtered_config)


def setup_model_and_tokenizer(config: TextRegressionConfig):
    """Setup model and tokenizer for text regression"""
    if config.task == "text_regression":
        return setup_model_and_tokenizer_regression(config)
    elif config.task == "text_classification":
        return setup_model_and_tokenizer_classification(config)
    else:
        raise ValueError(f"Invalid task: {config.task}")

def setup_model_and_tokenizer_regression(config: TextRegressionConfig):
    """Setup model and tokenizer for text regression"""
    # Setup model config for regression (single output)
    model_config = AutoConfig.from_pretrained(config.base_model, num_labels=1)
    model_config._num_labels = 1
    label2id = {"target": 0}
    model_config.label2id = label2id
    model_config.id2label = {v: k for k, v in label2id.items()}
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.base_model)
    tokenizer.pad_token = tokenizer.eos_token

    # Load model
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            config.base_model,
            config=model_config,
            ignore_mismatched_sizes=True,
        )
        if isinstance(model.config.eos_token_id, list):
            model.config.pad_token_id = model.config.eos_token_id[0]
        else:
            model.config.pad_token_id = model.config.eos_token_id
    except OSError:
        model = AutoModelForSequenceClassification.from_pretrained(
            config.base_model,
            config=model_config,
            from_tf=True,
            ignore_mismatched_sizes=True,
        )

    return model, tokenizer


def setup_model_and_tokenizer_classification(config: TextRegressionConfig):
    """Setup model and tokenizer for classification"""
    model_config = AutoConfig.from_pretrained(config.base_model, num_labels=2)
    model_config._num_labels = 2
    id2label = {0: "NEGATIVE", 1: "POSITIVE"}
    model_config.id2label = id2label
    label2id = {v: k for k, v in id2label.items()}
    model_config.label2id = label2id

    tokenizer = AutoTokenizer.from_pretrained(config.base_model)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        config.base_model,
        config=model_config,
        ignore_mismatched_sizes=True,
    )
    
    # Set pad_token_id in model config
    if isinstance(model.config.eos_token_id, list):
        model.config.pad_token_id = model.config.eos_token_id[0]
    else:
        model.config.pad_token_id = model.config.eos_token_id

    return model, tokenizer
    


def load_datasets(config: TextRegressionConfig, tokenizer: AutoTokenizer):
    """Load training and validation datasets"""
    # Load training data
    if isinstance(config.data_path, list):
        data_paths = config.data_path
    else:
        data_paths = [config.data_path]
    
    train_data = None
    valid_data = None
    
    # Load training datasets
    for data_path in data_paths:
        logger.info(f"Loading training data from: {data_path}")
        
        # Check if it's a directory (HF dataset format) or JSONL file(s)
        if Path(data_path).is_dir():
            logger.info("Loading dataset from disk (HF format)")
            dataset = load_from_disk(data_path)
            current_train = dataset[config.train_split]
            current_valid = dataset[config.valid_split] if config.valid_split else None
        elif data_path.endswith('.jsonl') or data_path.endswith('.json'):
            # Load JSONL file
            logger.info("Loading JSONL dataset")
            current_train = load_dataset("json", data_files=data_path, split="train")
            current_valid = None  # JSONL files don't have built-in validation splits
        else:
            # Assume it's a dataset name/path
            current_train = load_dataset(data_path, split=config.train_split)
            current_valid = load_dataset(data_path, split=config.valid_split) if config.valid_split else None
        
        # Concatenate training datasets if we have multiple files
        if train_data is None:
            train_data = current_train
        else:
            from datasets import concatenate_datasets
            train_data = concatenate_datasets([train_data, current_train])
        
        # Concatenate validation data from training sources (if any)
        if current_valid is not None:
            if valid_data is None:
                valid_data = current_valid
            else:
                from datasets import concatenate_datasets
                valid_data = concatenate_datasets([valid_data, current_valid])
    
    # Load separate validation data if specified
    if config.validation_path is not None:
        if isinstance(config.validation_path, list):
            validation_paths = config.validation_path
        else:
            validation_paths = [config.validation_path]
        
        validation_data = None
        for val_path in validation_paths:
            logger.info(f"Loading validation data from: {val_path}")
            
            if Path(val_path).is_dir():
                logger.info("Loading validation dataset from disk (HF format)")
                dataset = load_from_disk(val_path)
                current_val = dataset[config.valid_split or "validation"]
            elif val_path.endswith('.jsonl') or val_path.endswith('.json'):
                logger.info("Loading validation JSONL dataset")
                current_val = load_dataset("json", data_files=val_path, split="train")
            else:
                current_val = load_dataset(val_path, split=config.valid_split or "validation")
            
            # Concatenate validation datasets
            if validation_data is None:
                validation_data = current_val
            else:
                from datasets import concatenate_datasets
                validation_data = concatenate_datasets([validation_data, current_val])
        
        # Use separate validation data (overrides any validation data from training sources)
        valid_data = validation_data
    
    # Apply dataset size limits
    if config.limit_train_size is not None and len(train_data) > config.limit_train_size:
        logger.info(f"Limiting training dataset from {len(train_data)} to {config.limit_train_size} examples")
        train_data = train_data.shuffle(seed=42).select(range(config.limit_train_size))
    
    if valid_data is not None and config.limit_val_size is not None and len(valid_data) > config.limit_val_size:
        logger.info(f"Limiting validation dataset from {len(valid_data)} to {config.limit_val_size} examples")
        valid_data = valid_data.shuffle(seed=42).select(range(config.limit_val_size))
        
    def filter_on_length(example):
        prompt = example[config.text_column]
        length = len(tokenizer.encode(prompt, add_special_tokens=True))
        return length <= config.max_seq_length
    
    # def add_label(example):
    #     example["label"] = (example[config.target_column] / 100 )
    
    train_data = train_data.filter(filter_on_length, num_proc=8)
    valid_data = valid_data.filter(filter_on_length, num_proc=8) if valid_data is not None else None
    
    # scale labels by 100
    # Fix: Use the correct column name from config
    train_data = train_data.map(lambda x: {config.target_column: x[config.target_column] / 100.0}, num_proc=8)
    valid_data = valid_data.map(lambda x: {config.target_column: x[config.target_column] / 100.0}, num_proc=8) if valid_data is not None else None
    
    if config.task == "text_classification":
    
        train_data = train_data.map(lambda x: {"classification_label": int(x[config.target_column] == 1.0)}, num_proc=8)
        valid_data = valid_data.map(lambda x: {"classification_label": int(x[config.target_column] == 1.0)}, num_proc=8) if valid_data is not None else None
        config.target_column = "classification_label"
        # mean_number_of_true = np.mean(train_data["classification_label"])
        # logger.info(f"Mean number of true labels in training data: {mean_number_of_true}")
        # logger.info(f"Mean number of false labels in training data: {1 - mean_number_of_true}")
        # mean_number_of_true = np.mean(valid_data["classification_label"]) if valid_data is not None else None
        # logger.info(f"Mean number of true labels in validation data: {mean_number_of_true}")
        # logger.info(f"Mean number of false labels in validation data: {1 - mean_number_of_true}")
    
    # If no validation data but we want to evaluate, create a validation split
    if valid_data is None and config.valid_split is not None:
        logger.info("No validation data found, but valid_split specified. Creating validation split from training data.")
        # Use 10% for validation by default
        split_data = train_data.train_test_split(test_size=0.1, seed=42)
        train_data = split_data['train']
        valid_data = split_data['test']
        
        # Apply validation limit after splitting
        if config.limit_val_size is not None and len(valid_data) > config.limit_val_size:
            logger.info(f"Limiting validation dataset from {len(valid_data)} to {config.limit_val_size} examples")
            valid_data = valid_data.shuffle(seed=42).select(range(config.limit_val_size))
    
    logger.info(f"Final dataset sizes - Train: {len(train_data)}, Valid: {len(valid_data) if valid_data else 0}")
    
    return train_data, valid_data


def init_wandb(cfg): 
    if cfg.wandb_project:
        os.environ["WANDB_PROJECT"] = cfg.wandb_project
    if cfg.wandb_run_name:
        os.environ["WANDB_RUN_NAME"] = cfg.wandb_run_name
        
    # Initialize wandb run with additional metadata
    wandb_kwargs = {}
    if cfg.wandb_tags:
        wandb_kwargs["tags"] = cfg.wandb_tags
    if cfg.wandb_notes:
        wandb_kwargs["notes"] = cfg.wandb_notes
    if cfg.wandb_group:
        wandb_kwargs["group"] = cfg.wandb_group
    
    wandb_kwargs["config"] = copy.deepcopy(cfg.__dict__)
    
    # # Let transformers handle the wandb init, but set up metadata
    # if wandb_kwargs:
    #     # Store for later use in training args
    #     cfg._wandb_init_kwargs = wandb_kwargs
        
    logger.info(f"Wandb configured for project: {cfg.wandb_project}")
    
    # Initialize wandb if configured with metadata
    if cfg.report_to == "wandb" and hasattr(cfg, '_wandb_init_kwargs'):
        try:
            import wandb
            wandb.init(**cfg._wandb_init_kwargs)
        except ImportError:
            pass
    else: 
        import wandb
        wandb.init()
        
        
        


class RegressionTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        # labels /= 100.0 # they were multiplied by 100 in the dataset
        # import pdb; pdb.set_trace()
        outputs = model(**inputs)
        logits = outputs.get('logits')
        # loss_fct = MSELoss()
        loss_fct = BCEWithLogitsLoss()
        # import pdb; pdb.set_trace()
        # print(f"logits: {logits.shape}, labels: {labels.shape}")
        # print(f"logits: {logits}, labels: {labels}")
        # print(f"logits.squeeze(): {logits.squeeze()}, labels.squeeze(): {labels.squeeze()}")
        loss = loss_fct(logits.squeeze(), labels.squeeze())
        
        return (loss, outputs) if return_outputs else loss
    
    
class ClassificationTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get('logits')
        loss_fct = CrossEntropyLoss()
        loss = loss_fct(logits.squeeze(), labels.squeeze())

        return (loss, outputs) if return_outputs else loss
    


def create_training_arguments(config: TextRegressionConfig, has_validation: bool) -> TrainingArguments:
    """Create training arguments from config"""
    
    # Calculate logging steps if not specified
    logging_steps = config.logging_steps
    
    args_dict = {
        "output_dir": config.output_dir,
        "per_device_train_batch_size": config.batch_size,
        "per_device_eval_batch_size": 2 * config.batch_size,
        "learning_rate": config.lr,
        "num_train_epochs": config.epochs,
        "eval_strategy": config.eval_strategy if has_validation else "no",
        "eval_steps": config.eval_steps if has_validation else None,
        "logging_steps": logging_steps,
        "save_total_limit": config.save_total_limit,
        "save_strategy": config.eval_strategy if has_validation else "epoch",
        "save_steps": config.checkpointing_steps if has_validation else None,
        "gradient_accumulation_steps": config.gradient_accumulation,
        "report_to": [config.report_to] if config.report_to != "none" and config.report_to != "null" else [],
        "lr_scheduler_type": config.scheduler,
        "optim": config.optimizer,
        "warmup_ratio": config.warmup_ratio,
        "load_best_model_at_end": has_validation,
        "ddp_find_unused_parameters": False,
        "dataloader_pin_memory": config.dataloader_pin_memory,
        "use_liger_kernel": config.use_liger_kernel,
        # "compute_metrics": utils.single_column_regression_metrics,
    }
    
    # Add metric selection for best model if specified
    if has_validation and config.metric_for_best_model is not None:
        args_dict["metric_for_best_model"] = config.metric_for_best_model
        if config.greater_is_better is not None:
            args_dict["greater_is_better"] = config.greater_is_better
        logger.info(f"Best model will be selected based on: {config.metric_for_best_model} "
                   f"(greater_is_better={config.greater_is_better})")
    
    # Set mixed precision
    if config.mixed_precision == "fp16":
        args_dict["fp16"] = True
    elif config.mixed_precision == "bf16":
        args_dict["bf16"] = True
    
    # Add FSDP configuration if enabled
    if config.use_fsdp:
        args_dict["fsdp"] = ["full_shard", "auto_wrap", "activation_checkpointing"]
        args_dict["fsdp_config"] = {
            "fsdp_min_num_params": config.fsdp_min_num_params,
        }
        logger.info(f"FSDP enabled with min_num_params: {config.fsdp_min_num_params}")
    
    return TrainingArguments(**args_dict)


def train(config: TextRegressionConfig):
    """Main training function"""
    logger.info(f"Starting text regression training with model: {config.base_model}")
    
    # Setup model and tokenizer
    model, tokenizer = setup_model_and_tokenizer(config)
    
    # Load datasets
    train_data, valid_data = load_datasets(config, tokenizer)
    
    # Create dataset objects
    dataset_class = TextRegressionDataset if config.task == "text_regression" else TextClassificationDataset
    train_dataset = dataset_class(
        data=train_data, 
        tokenizer=tokenizer, 
        config=config
    )
    
    valid_dataset = None
    if valid_data is not None:
        valid_dataset = dataset_class(
            data=valid_data,
            tokenizer=tokenizer,
            config=config
        )
    
    # Create training arguments
    training_args = create_training_arguments(config, valid_dataset is not None)
    
    # Setup callbacks
    callbacks = []
    # if valid_dataset is not None:
    #     early_stop = EarlyStoppingCallback(
    #         early_stopping_patience=config.early_stopping_patience,
    #         early_stopping_threshold=config.early_stopping_threshold,
    #     )
    #     callbacks.append(early_stop)
    
    # Initialize wandb
    init_wandb(config)
    
    # Create trainer
    trainer_class = RegressionTrainer if config.task == "text_regression" else ClassificationTrainer
    compute_metrics_func = single_column_regression_metrics if config.task == "text_regression" else single_column_classification_metrics
    
    trainer = trainer_class(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        callbacks=callbacks,
        compute_metrics=compute_metrics_func,
    )   
    
    # Remove printer callback for cleaner output
    trainer.remove_callback(PrinterCallback)
    
    # Train
    logger.info("Starting training...")
    trainer.train(resume_from_checkpoint=config.resume_from_checkpoint)
    
    # Save model
    logger.info("Saving model...")
    trainer.save_model(config.project_name)
    tokenizer.save_pretrained(config.project_name)
    
    # Create and save model card
    # model_card = utils.create_model_card(config, trainer)
    # with open(f"{config.project_name}/README.md", "w") as f:
    #     f.write(model_card)
    
    logger.info(f"Training completed. Model saved to {config.project_name}")


def main():
    parser = argparse.ArgumentParser(description="Text regression trainer")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    args = parser.parse_args()
    
    # Load config and train
    config = load_config(args.config)
    train(config)


if __name__ == "__main__":
    main()
