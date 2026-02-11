# from unsloth import FastLanguageModel
import torch
import yaml
import os
from dataclasses import dataclass, field
from typing import Union, List, Optional
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    TrainingArguments,
    DataCollatorForSeq2Seq
)
from trl import SFTTrainer, SFTConfig, DPOTrainer, DPOConfig, GRPOTrainer, GRPOConfig
from datasets import load_dataset, Dataset
import json
import logging
from pathlib import Path
from abc import ABC, abstractmethod
import dotenv
from peft import LoraConfig, PeftModel, get_peft_model
from joblib import Parallel, delayed
from tqdm import tqdm
import hashlib



dotenv.load_dotenv('/workspaces/decompile_search/.dotenv')

hf_token = os.environ.get("HF_TOKEN")
assert hf_token is not None, "HF_TOKEN is not set"
assert hf_token != "", "HF_TOKEN is empty"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class BaseTrainingConfig:
    """Base configuration class with common training parameters"""
    # Dataset paths
    input_jsonl: Union[str, List[str]]
    output_directory: str
    validation_jsonl: Optional[Union[str, List[str]]] = None  # Path(s) to separate validation file(s)
    
    # Dataset params 
    max_input_length: int = 3072
    max_output_length: int = 1024
    
    # Model configuration
    torch_dtype: str = "float16"
    # device_map: str = "auto"
    trust_remote_code: bool = True
    
    # CUDA configuration
    cuda_visible_devices: Optional[str] = None  # e.g., "0,1" or "0" or None for all available
    
    # Training parameters
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 2
    learning_rate: float = 2e-5
    warmup_steps: int = 100
    logging_steps: int = 10
    save_steps: int = 500
    per_device_eval_batch_size: int = 2
    
    # Optimization
    fp16: bool = False
    bf16: bool = True
    gradient_checkpointing: bool = True
    dataloader_pin_memory: bool = False
    use_liger_kernel: bool = False
    
    # Validation
    val_size: Union[float, int] = 0.1
    do_eval: bool = True
    eval_steps: int = 250
    
    # Misc
    seed: int = 42
    report_to: str = "none"  # "wandb", "tensorboard", "none"
    save_total_limit: int = 2
    limit_dataset_size: int = None
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False
    filter_example_on_length: bool = True
    
    # Wandb configuration
    wandb_project: Optional[str] = None
    wandb_run_name: Optional[str] = None
    wandb_tags: Optional[List[str]] = None
    wandb_notes: Optional[str] = None
    wandb_group: Optional[str] = None
    
    # LoRA configuration
    use_lora: bool = False
    lora_rank: int = 128
    lora_alpha: int = 128
    lora_dropout: float = 0.0
    # target_modules: Optional[List[str]] = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    # default factory is to use all modules
    target_modules: Optional[List[str]] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    


@dataclass
class SFTConfig(BaseTrainingConfig):
    # Model configuration specific to SFT
    model_name_or_path: str = "meta-llama/Llama-3.2-1B-Instruct"
    
    # Dataset columns (prompt-completion format)
    prompt_column: str = "prompt"
    completion_column: str = "completion"
    
    # SFT specific parameters
    max_seq_length: int = 4096
    group_by_length: bool = True
    
    # Override defaults for SFT
    learning_rate: float = 2e-5
    num_train_epochs: int = 3


@dataclass 
class DPOTrainingConfig(BaseTrainingConfig):
    # Model configuration specific to DPO
    sft_model_path: str = "meta-llama/Llama-3.2-1B-Instruct"
    
    # Dataset columns
    prompt_column: str = "prompt"
    chosen_column: str = "chosen"
    rejected_column: str = "rejected"
    
    # DPO specific parameters
    beta: float = 0.1
    loss_type: str = "sigmoid"  # or "hinge", "ipo", "kto"
    max_length: int = 1024
    max_target_length: int = 512
    max_prompt_length: int = 512
    remove_unused_columns: bool = False
    
    # Override defaults for DPO
    learning_rate: float = 5e-7
    num_train_epochs: int = 1
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    per_device_eval_batch_size: int = 1
    warmup_steps: int = 50
    save_steps: int = 250


@dataclass
class GRPOConfig(BaseTrainingConfig):
    # Model configuration specific to GRPO
    dpo_model_path: str = "meta-llama/Llama-3.2-1B-Instruct"
    
    # Dataset columns
    prompt_column: str = "prompt"
    
    # GRPO specific parameters
    num_sample_generations: int = 4
    max_new_tokens: int = 256
    temperature: float = 0.8
    do_sample: bool = True
    top_p: float = 0.9
    
    # Override defaults for GRPO
    learning_rate: float = 1e-6
    num_train_epochs: int = 1
    warmup_steps: int = 10
    save_steps: int = 100
    do_eval: bool = False  # GRPO eval can be expensive


class BaseTrainerWrapper(ABC):
    """Base trainer wrapper with common functionality"""
    
    def __init__(self, config: BaseTrainingConfig):
        self.config = config
        self.tokenizer = None
        self.model = None
        self.trainer = None
        self._setup_cuda_environment()
        self._setup_wandb()
    
    def _setup_cuda_environment(self):
        """Setup CUDA environment and device visibility"""
        if self.config.cuda_visible_devices is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(self.config.cuda_visible_devices)
            logger.info(f"Set CUDA_VISIBLE_DEVICES to: {self.config.cuda_visible_devices}")
            assert torch.cuda.is_available(), "CUDA is not available"
            n_devices = len(self.config.cuda_visible_devices.split(","))
            num_gpus = torch.cuda.device_count()
            assert n_devices <= num_gpus, f"Number of devices ({n_devices}) does not match number of GPUs ({num_gpus})"
            logger.info(f"Using {n_devices} GPU(s)")
        
        # # Log CUDA availability and device info
        # if torch.cuda.is_available():
        #     num_gpus = torch.cuda.device_count()
        #     logger.info(f"CUDA available: {num_gpus} GPU(s) detected")
        #     for i in range(num_gpus):
        #         gpu_name = torch.cuda.get_device_name(i)
        #         gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3  # GB
        #         logger.info(f"  GPU {i}: {gpu_name} ({gpu_memory:.1f}GB)")
            
            # Show which GPUs are visible after CUDA_VISIBLE_DEVICES
            visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "all")
            logger.info(f"CUDA_VISIBLE_DEVICES: {visible_devices}")
        else:
            logger.warning("CUDA not available - training will use CPU (very slow)")
        
    def _setup_wandb(self):
        """Setup wandb if configured"""
        if self.config.report_to == "wandb":
            try:
                import wandb
                
                # Set wandb environment variables if provided
                if self.config.wandb_project:
                    os.environ["WANDB_PROJECT"] = self.config.wandb_project
                if self.config.wandb_run_name:
                    os.environ["WANDB_RUN_NAME"] = self.config.wandb_run_name
                    
                # Initialize wandb run with additional metadata
                wandb_kwargs = {}
                if self.config.wandb_tags:
                    wandb_kwargs["tags"] = self.config.wandb_tags
                if self.config.wandb_notes:
                    wandb_kwargs["notes"] = self.config.wandb_notes
                if self.config.wandb_group:
                    wandb_kwargs["group"] = self.config.wandb_group
                    
                # Add config as wandb config
                wandb_kwargs["config"] = self.config.__dict__
                
                # Let transformers handle the wandb init, but set up metadata
                if wandb_kwargs:
                    # Store for later use in training args
                    self._wandb_init_kwargs = wandb_kwargs
                    
                logger.info(f"Wandb configured for project: {self.config.wandb_project}")
                
                # Initialize wandb if configured with metadata
                if self.config.report_to == "wandb" and hasattr(self, '_wandb_init_kwargs'):
                    try:
                        import wandb
                        wandb.init(**self._wandb_init_kwargs)
                    except ImportError:
                        pass
                else: 
                    import wandb
                    wandb.init()
                
            except ImportError:
                logger.warning("wandb not installed but report_to='wandb'. Install with: pip install wandb")
                self.config.report_to = "none"
        
    def _get_torch_dtype(self):
        """Convert string dtype to torch dtype"""
        dtype_map = {
            "float16": torch.float16, 
            "bfloat16": torch.bfloat16, 
            "float32": torch.float32
        }
        return dtype_map.get(self.config.torch_dtype, torch.float16)
    
    def _setup_tokenizer(self, model_path: str):
        """Setup tokenizer with padding token"""
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def _load_model(self, model_path: str): 
        """Load model with common configuration"""
        # if self.config.use_lora:
        #     model, tokenizer = FastLanguageModel.from_pretrained(
        #         model_path,
        #         max_seq_length=self.config.max_seq_length,
        #         torch_dtype=self._get_torch_dtype(),
        #         trust_remote_code=self.config.trust_remote_code,
        #         # attn_implementation="flash_attention_2",
        #     )
        #     model = FastLanguageModel.get_peft_model(model,
        #         r=self.config.lora_rank,
        #         lora_alpha=self.config.lora_alpha,
        #         lora_dropout=self.config.lora_dropout,
        #         target_modules=self.config.target_modules,
        #     )
        # else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=self._get_torch_dtype(),
            # device_map=self.config.device_map,
            trust_remote_code=self.config.trust_remote_code, 
            attn_implementation="flash_attention_2"
            )
        # model = torch.compile(model)
        return model
    
    def _make_filtered_dataset_name(self, split: str):
        if isinstance(self.config.input_jsonl, str):
            _input_jsonl = self.config.input_jsonl
        else:
            _input_jsonl = self.config.input_jsonl[0]
            hsh = hashlib.sha256(" ".join(self.config.input_jsonl).encode()).hexdigest()[:24]
            split += f"_{hsh}"
        return os.path.join(os.path.dirname(_input_jsonl), os.path.basename(_input_jsonl).replace(".jsonl", f"_{self.config.max_input_length}_{split}_{self.config.limit_dataset_size}.jsonl"))
    
    def _load_raw_dataset(self):
        """Load raw dataset from JSONL files"""
        logger.info(f"Loading dataset: {self.config.input_jsonl}")
        
        if isinstance(self.config.input_jsonl, str):
            data_files = self.config.input_jsonl
        else:
            data_files = self.config.input_jsonl
            
        return load_dataset("json", data_files=data_files, split="train")
    
    def _load_validation_dataset(self):
        """Load validation dataset from separate JSONL file(s)"""
        if self.config.validation_jsonl is None:
            return None
        
        # Handle both single file and list of files
        validation_files = self.config.validation_jsonl
        if isinstance(validation_files, str):
            validation_files = [validation_files]
        
        # Check if files exist
        missing_files = [f for f in validation_files if not os.path.exists(f)]
        if missing_files:
            logger.warning(f"Validation files not found: {missing_files}")
            return None
            
        logger.info(f"Loading validation dataset: {self.config.validation_jsonl}")
        val_dataset = load_dataset("json", data_files=self.config.validation_jsonl, split="train")
        
        # Apply val_size to limit the validation dataset if specified
        if self.config.val_size > 0:
            original_size = len(val_dataset)
            if isinstance(self.config.val_size, float):
                # If val_size is a fraction, use it as a percentage
                limit_size = int(original_size * self.config.val_size)
            else:
                # If val_size is an integer, use it as absolute count
                limit_size = min(self.config.val_size, original_size)
            
            if limit_size < original_size:
                val_dataset = val_dataset.shuffle(seed=self.config.seed).select(range(limit_size))
                logger.info(f"Limited validation dataset from {original_size} to {limit_size} examples")
        
        return val_dataset
    
    def _split_dataset(self, dataset):
        """Split dataset into train/validation if configured"""
        # If external validation file is provided, use it instead of splitting
        if self.config.validation_jsonl is not None:
            validation_dataset = self._load_validation_dataset()
            if validation_dataset is not None:
                logger.info(f"Using external validation file: {self.config.validation_jsonl}")
                return dataset, validation_dataset
            else:
                logger.warning("External validation file specified but couldn't be loaded, falling back to splitting")
        
        # Default behavior: split the training dataset
        if self.config.do_eval and self.config.val_size > 0:
            split_dataset = dataset.train_test_split(
                test_size=self.config.val_size, 
                seed=self.config.seed
            )
            return split_dataset["train"], split_dataset["test"]
        else:
            return dataset, None
    
    def _create_base_training_args(self):
        """Create base training arguments common to all trainers"""
        args = {
            "output_dir": self.config.output_directory,
            "num_train_epochs": float(self.config.num_train_epochs),
            "per_device_train_batch_size": int(self.config.per_device_train_batch_size),
            "gradient_accumulation_steps": int(self.config.gradient_accumulation_steps),
            "learning_rate": float(self.config.learning_rate),
            "warmup_steps": int(self.config.warmup_steps),
            "logging_steps": int(self.config.logging_steps),
            "save_steps": int(self.config.save_steps),
            "fp16": bool(self.config.fp16),
            "bf16": bool(self.config.bf16),
            "use_liger_kernel": bool(self.config.use_liger_kernel),
            "per_device_eval_batch_size": int(self.config.per_device_eval_batch_size),
            # "gradient_checkpointing": self.config.gradient_checkpointing,
            "dataloader_pin_memory": bool(self.config.dataloader_pin_memory),
            "seed": int(self.config.seed),
            "report_to": [self.config.report_to],
            "save_total_limit": int(self.config.save_total_limit) if self.config.save_total_limit is not None else None,
            "fsdp": ["full_shard", "auto_wrap", "activation_checkpointing"],
            # "fsdp_config": {
            #     "fsdp_min_num_params": 1e8,  # Shard layers with >100M params
            # }
      
        }
        
        # Add wandb-specific args if using wandb
        if self.config.report_to == "wandb":
            if self.config.wandb_run_name:
                args["run_name"] = self.config.wandb_run_name
                
        return args
    
    def _add_evaluation_args(self, training_args: dict, has_eval_dataset: bool):
        """Add evaluation-specific arguments if evaluation is enabled"""
        if has_eval_dataset:
            training_args.update({
                "eval_strategy": "steps",
                "eval_steps": self.config.eval_steps,
                "load_best_model_at_end": self.config.load_best_model_at_end,
                "metric_for_best_model": self.config.metric_for_best_model,
                "greater_is_better": self.config.greater_is_better,
            })
        else:
            training_args["eval_strategy"] = "no"
        
        return training_args
    
    def _save_model_and_tokenizer(self):
        """Save the trained model and tokenizer"""
        self.trainer.save_model()
        self.tokenizer.save_pretrained(self.config.output_directory)
        logger.info(f"Model saved to {self.config.output_directory}")
    
    @abstractmethod
    def load_model_and_tokenizer(self):
        """Load model and tokenizer - must be implemented by subclasses"""
        pass
    
    @abstractmethod
    def load_dataset(self):
        """Load and format dataset - must be implemented by subclasses"""
        pass
    
    @abstractmethod
    def create_trainer(self, train_dataset, eval_dataset=None):
        """Create trainer instance - must be implemented by subclasses"""
        pass
    
    @abstractmethod
    def filter_example_on_length(self, dataset):
        """Filter examples on length - must be implemented by subclasses"""
        pass
    
    def train(self, resume_from_checkpoint=None):
        """Main training loop - common across all trainers"""
        logger.info(f"Starting {self.__class__.__name__} training...")
        
        # # Initialize wandb if configured with metadata
        # if self.config.report_to == "wandb" and hasattr(self, '_wandb_init_kwargs'):
        #     try:
        #         import wandb
        #         wandb.init(**self._wandb_init_kwargs)
        #     except ImportError:
        #         pass
        
        train_dataset, eval_dataset = self.load_dataset()
        
        # Filter datasets before creating trainer
        if self.config.filter_example_on_length:
            train_filtered_path = self._make_filtered_dataset_name("train")
            val_filtered_path = self._make_filtered_dataset_name("val")
            
            # Check if cached filtered datasets exist
            if os.path.exists(train_filtered_path) and (eval_dataset is None or os.path.exists(val_filtered_path)):
                logger.info(f"Loading filtered datasets from cache...")
                train_dataset = load_dataset("json", data_files=train_filtered_path, split="train")
                logger.info(f"Loaded cached train dataset: {len(train_dataset)} examples")
                
                if eval_dataset is not None:
                    eval_dataset = load_dataset("json", data_files=val_filtered_path, split="train")
                    logger.info(f"Loaded cached eval dataset: {len(eval_dataset)} examples")
            else:
                # Filter and save datasets
                logger.info(f"Filtering datasets based on length limits...")
                original_train_size = len(train_dataset)
                # train_dataset = train_dataset.filter(self.filter_example_on_length)
                # train_dataset = self.parallel_manually_filter_dataset(train_dataset)
                train_dataset = self.manually_filter_dataset(train_dataset)
                # if os.environ.get('LOCAL_RANK', 0) == 0:
                train_dataset.to_json(train_filtered_path)
                filtered_train_size = len(train_dataset)
                logger.info(f"Train dataset: {original_train_size} -> {filtered_train_size} examples after filtering")
                logger.info(f"Saved filtered train dataset to: {train_filtered_path}")
            
                if eval_dataset is not None:
                    original_eval_size = len(eval_dataset)
                    # eval_dataset = eval_dataset.filter(self.filter_example_on_length)
                    # eval_dataset = self.parallel_manually_filter_dataset(eval_dataset)
                    eval_dataset = self.manually_filter_dataset(eval_dataset)
                    # if os.environ.get('LOCAL_RANK', 0) == 0:
                    eval_dataset.to_json(val_filtered_path)
                    filtered_eval_size = len(eval_dataset)
                    logger.info(f"Eval dataset: {original_eval_size} -> {filtered_eval_size} examples after filtering")
                    logger.info(f"Saved filtered eval dataset to: {val_filtered_path}")
        
        self.create_trainer(train_dataset, eval_dataset)
        self.trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        self._save_model_and_tokenizer()
        
        # Finish wandb run
        if self.config.report_to == "wandb":
            try:
                import wandb
                wandb.finish()
            except ImportError:
                pass
                
        logger.info("Training completed.")


class SFTTrainerWrapper(BaseTrainerWrapper):
    def __init__(self, config: SFTConfig):
        super().__init__(config)
        
    def load_model_and_tokenizer(self):
        logger.info(f"Loading model and tokenizer: {self.config.model_name_or_path}")
        self._setup_tokenizer(self.config.model_name_or_path)
        self.model = self._load_model(self.config.model_name_or_path)
        
        if self.config.use_lora:
            lora_config = LoraConfig(
                task_type="CAUSAL_LM",
                r=self.config.lora_rank,
                lora_alpha=self.config.lora_alpha,
                lora_dropout=self.config.lora_dropout,
                bias="none",
                target_modules=self.config.target_modules,
            )
            self.model = get_peft_model(self.model, lora_config)
        
        
    def load_dataset(self):
        dataset = self._load_raw_dataset()
        
        # Validate required columns exist for prompt-completion format
        required_cols = [self.config.prompt_column, self.config.completion_column]
        missing_cols = [col for col in required_cols if col not in dataset.column_names]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        if self.config.limit_dataset_size is not None:
            # shuffle / random 
            dataset = dataset.shuffle(seed=42)
            dataset = dataset.select(range(self.config.limit_dataset_size))
            
        train_dataset, eval_dataset = self._split_dataset(dataset)
        
        # Validate validation dataset columns if it exists
        if eval_dataset is not None:
            missing_cols = [col for col in required_cols if col not in eval_dataset.column_names]
            if missing_cols:
                raise ValueError(f"Missing required columns in validation dataset: {missing_cols}")
                
        return train_dataset, eval_dataset
    
    def manually_filter_dataset(self, dataset):
        new_rows = []
        for example in tqdm(dataset):
            if self.filter_example_on_length(example):
                new_rows.append(example)
        new_dataset = Dataset.from_list(new_rows)
        return new_dataset
    
    def filter_example_on_length_parallel_wrapper(self, example):
        return self.filter_example_on_length(example), example
    
    def parallel_manually_filter_dataset(self, dataset):
        new_rows = []
        for result in Parallel(n_jobs=8)(delayed(self.filter_example_on_length_parallel_wrapper)(example) for example in dataset):
            if result[0]:
                new_rows.append(result[1])
        new_dataset = Dataset.from_list(new_rows)
        return new_dataset
    
    def filter_example_on_length(self, example):
        prompt = example[self.config.prompt_column]
        completion = example[self.config.completion_column]
        
        # Tokenize with add_special_tokens=True to match training behavior
        # Use return_tensors=None to avoid keeping tensors in memory
        tokenized_prompt = self.tokenizer.encode(prompt, add_special_tokens=True)
        tokenized_completion = self.tokenizer.encode(completion, add_special_tokens=True)
        
        # Check lengths and return result immediately
        prompt_ok = len(tokenized_prompt) <= self.config.max_input_length
        completion_ok = len(tokenized_completion) <= self.config.max_output_length
        
        # Clear references to help garbage collection
        del tokenized_prompt, tokenized_completion
        
        return prompt_ok and completion_ok
    
    def create_trainer(self, train_dataset, eval_dataset=None):
        training_args_dict = self._create_base_training_args()
        training_args_dict = self._add_evaluation_args(training_args_dict, eval_dataset is not None)
        
        # Add SFT-specific arguments
        training_args_dict.update({
            "group_by_length": self.config.group_by_length,
            "remove_unused_columns": False,
        })
        
        training_args = TrainingArguments(**training_args_dict)
        
        # Create SFTConfig for the trainer
        # sft_config = SFTConfig(
        #     # max_length=self.config.max_seq_length,  # Use max_length instead of max_seq_length
        #     # dataset_text_field="text",  # Our combined text column
        #     # packing=False,  # Disable packing for simplicity
        # )
        
        # Use TRL's native prompt-completion support
        self.trainer = SFTTrainer(
            model=self.model,
            processing_class=self.tokenizer,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            args=training_args,
            # sft_config=sft_config,
        )


class DPOTrainerWrapper(BaseTrainerWrapper):
    def __init__(self, config: DPOTrainingConfig):
        super().__init__(config)
        self.ref_model = None
        
    def load_model_and_tokenizer(self):
        logger.info(f"Loading SFT model: {self.config.sft_model_path}")
        self._setup_tokenizer(self.config.sft_model_path)
        self.model = self._load_model(self.config.sft_model_path)
        # Reference model - can be None to use the same model
        self.ref_model = None  # DPO will use same model as reference
        
    def load_dataset(self):
        dataset = self._load_raw_dataset()
        
        if self.config.limit_dataset_size is not None:
            dataset = dataset.shuffle(seed=42)
            dataset = dataset.select(range(self.config.limit_dataset_size))
        
        # Validate required columns
        required_cols = [
            self.config.prompt_column, 
            self.config.chosen_column, 
            self.config.rejected_column
        ]
        missing_cols = [col for col in required_cols if col not in dataset.column_names]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        train_dataset, eval_dataset = self._split_dataset(dataset)
        
        # Validate validation dataset columns if it exists
        if eval_dataset is not None:
            missing_cols = [col for col in required_cols if col not in eval_dataset.column_names]
            if missing_cols:
                raise ValueError(f"Missing required columns in validation dataset: {missing_cols}")
                
        return train_dataset, eval_dataset
    
    def filter_example_on_length(self, example):
        prompt = example[self.config.prompt_column]
        chosen = example[self.config.chosen_column]
        rejected = example[self.config.rejected_column]
        
        # Tokenize with add_special_tokens=True to match training behavior
        tokenized_prompt = self.tokenizer.encode(prompt, add_special_tokens=True)
        tokenized_chosen = self.tokenizer.encode(chosen, add_special_tokens=True)
        tokenized_rejected = self.tokenizer.encode(rejected, add_special_tokens=True)
        
        if (len(tokenized_prompt) <= self.config.max_input_length and 
            len(tokenized_chosen) <= self.config.max_output_length and 
            len(tokenized_rejected) <= self.config.max_output_length):
            return True
        else:
            return False
    
    def create_trainer(self, train_dataset, eval_dataset=None):
        training_args_dict = self._create_base_training_args()
        training_args_dict = self._add_evaluation_args(training_args_dict, eval_dataset is not None)
        
        # Add DPO-specific arguments
        training_args_dict["remove_unused_columns"] = self.config.remove_unused_columns
        
        # Import TRL's DPOConfig with alias to avoid confusion
        from trl import DPOConfig as TRLDPOConfig
        
        # Create DPOConfig with training args and DPO-specific parameters
        dpo_config = TRLDPOConfig(
            **training_args_dict,
            beta=float(self.config.beta),
            loss_type=[self.config.loss_type],  # loss_type expects a list
            max_length=int(self.config.max_length) if self.config.max_length is not None else None,
            max_completion_length=int(self.config.max_target_length) if self.config.max_target_length is not None else None,
            max_prompt_length=int(self.config.max_prompt_length) if self.config.max_prompt_length is not None else None,
        )
        
        self.trainer = DPOTrainer(
            model=self.model,
            ref_model=self.ref_model,
            args=dpo_config,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=self.tokenizer,
        )


class GRPOTrainerWrapper(BaseTrainerWrapper):
    def __init__(self, config: 'GRPOConfig'):  # Use string annotation to avoid conflict with TRL's GRPOConfig
        super().__init__(config)
        
    def load_model_and_tokenizer(self):
        logger.info(f"Loading DPO model: {self.config.dpo_model_path}")
        self._setup_tokenizer(self.config.dpo_model_path)
        self.model = self._load_model(self.config.dpo_model_path)
        
    def load_dataset(self):
        dataset = self._load_raw_dataset()
        
        # Validate prompt column exists
        if self.config.prompt_column not in dataset.column_names:
            raise ValueError(f"Prompt column '{self.config.prompt_column}' not found in dataset")
        
        train_dataset, eval_dataset = self._split_dataset(dataset)
        
        # Validate validation dataset columns if it exists
        if eval_dataset is not None and self.config.validation_jsonl is not None:
            if self.config.prompt_column not in eval_dataset.column_names:
                raise ValueError(f"Prompt column '{self.config.prompt_column}' not found in validation dataset")
                
        return train_dataset, eval_dataset
    
    def filter_example_on_length(self, example):
        prompt = example[self.config.prompt_column]
        
        # Tokenize with add_special_tokens=True to match training behavior
        tokenized_prompt = self.tokenizer.encode(prompt, add_special_tokens=True)
        
        # For GRPO, we only check input length since responses are generated
        # But we should also consider the max_new_tokens to ensure total sequence fits
        if len(tokenized_prompt) <= self.config.max_input_length:
            # Additional check: ensure prompt + max_new_tokens doesn't exceed model's max length
            total_expected_length = len(tokenized_prompt) + self.config.max_new_tokens
            # Use a reasonable model max length if not specified (most models are 4096 or 8192)
            model_max_length = getattr(self.tokenizer, 'model_max_length', 4096)
            if model_max_length == float('inf'):  # Some tokenizers return inf
                model_max_length = 4096
            
            return total_expected_length <= model_max_length
        else:
            return False
    
    def create_trainer(self, train_dataset, eval_dataset=None):
        training_args_dict = self._create_base_training_args()
        training_args_dict = self._add_evaluation_args(training_args_dict, eval_dataset is not None)
        
        # Add GRPO-specific arguments
        training_args_dict["remove_unused_columns"] = False
        
        # Import TRL's GRPOConfig with alias to avoid conflict
        from trl import GRPOConfig as TRLGRPOConfig
        
        # Create GRPOConfig which extends TrainingArguments
        grpo_config = TRLGRPOConfig(
            **training_args_dict,
            num_generations=self.config.num_sample_generations,
            max_completion_length=self.config.max_new_tokens,
            temperature=self.config.temperature,
        )
        
        self.trainer = GRPOTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            args=grpo_config,
            # Note: num_sample_generations, max_new_tokens, temperature, do_sample, top_p 
            # are now handled by the GRPOConfig
        )


def load_config_from_yaml(yaml_path: str, config_class):
    """Load configuration from YAML file"""
    with open(yaml_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    return config_class(**config_dict)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Fine-tune models with SFT, DPO, or GRPO")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--mode", required=True, choices=["sft", "dpo", "grpo"], help="Training mode")
    parser.add_argument("--cuda-devices", type=str, help="CUDA visible devices (e.g., '0,1' or '0'). Overrides config file.")
    parser.add_argument("--n_jobs", type=int, help="Number of jobs to run in parallel. Overrides config file.")
    parser.add_argument("--resume_from_checkpoint", type=bool, help="Resume from checkpoint", default=False)
    args = parser.parse_args()
    
    trainer_classes = {
        "sft": (SFTConfig, SFTTrainerWrapper),
        "dpo": (DPOTrainingConfig, DPOTrainerWrapper),
        "grpo": (GRPOConfig, GRPOTrainerWrapper),
    }
    
    
    config_class, trainer_class = trainer_classes[args.mode]
    config = load_config_from_yaml(args.config, config_class)
    
    # Override CUDA devices if specified via command line
    if args.cuda_devices is not None:
        config.cuda_visible_devices = args.cuda_devices
        logger.info(f"Overriding CUDA devices from command line: {args.cuda_devices}")
    
    trainer = trainer_class(config)
    trainer.load_model_and_tokenizer()
    
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    # trainer.train()


if __name__ == "__main__":
    main()