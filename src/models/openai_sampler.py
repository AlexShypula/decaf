from typing import List, Optional, Dict, Any, Union
from dataclasses import dataclass
import os
import time
import traceback
from openai import OpenAI
import tiktoken
import logging
import json
from src.models.vllm_sampler import CompletionOutput, RequestOutput

import dotenv
dotenv.load_dotenv('/workspaces/decompile_search/.dotenv')

assert os.environ.get("OPENAI_API_KEY") is not None, "OPENAI_API_KEY is not set"
assert os.environ.get("OPENAI_API_KEY") != "", "OPENAI_API_KEY is empty"
assert os.environ.get("OPENAI_API_ORG") is not None, "OPENAI_API_ORG is not set"
assert os.environ.get("OPENAI_API_ORG") != "", "OPENAI_API_ORG is empty"

from pydantic import BaseModel

class DecompiledOutputResponse(BaseModel):
    explanation: str
    executable_c_code: str

logger = logging.getLogger(__name__)

# Buffer tokens to prevent hitting context limits
BUFFER_TOKENS = 32

TOTAL_MAX_TOKENS = 128000


class OpenAISampler:
    """
    OpenAI API sampler that mimics the VLLM sampler interface using the new responses.create() API.
    This allows seamless integration with existing code that expects VLLM-style outputs.
    """
    system_prompt: str = "You are an expert at reverse engineering C code and code editing."
    
    def __init__(self, 
                 model_name: str = "gpt-5-mini",  # Default to a fast OpenAI model
                 tensor_parallel_size: int = 1,  # Ignored for OpenAI
                 max_model_len: int = 4096,
                 gpu_memory_utilization: float = 0.9,  # Ignored for OpenAI
                 trust_remote_code: bool = True,  # Ignored for OpenAI
                 n: int = 5,
                 top_p: float = 1.0,
                 temperature: float = 1.0,
                 stop_sequences: List[str] = None,
                 max_tokens: int = 4096,
                 visible_devices: Union[List[int], str] = None,  # Ignored for OpenAI
                 timeout: int = 60,
                 api_key: str = None,
                 base_url: str = None,
                 organization: str = None,
                 log_dir: str = None,  # For compatibility
                 port: int = None):  # For compatibility
        
        # Store parameters
        self.model_name = self._map_model_name(model_name)
        self.max_model_len = max_model_len
        self.n = n
        self.top_p = top_p if top_p is not None else 1.0
        self.temperature = temperature
        self.stop_sequences = stop_sequences or []
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_prompt_tokens = max_model_len // 2
        
        # Initialize OpenAI client
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key not provided and OPENAI_API_KEY environment variable not set")
        self.organization = organization or os.getenv("OPENAI_API_ORG")
        if not self.organization:
            raise ValueError("OpenAI organization not provided and OPENAI_API_ORG environment variable not set")
        
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=base_url,
            organization=self.organization,
            timeout=timeout,
            max_retries=3
        )
        
        # Initialize tokenizer for the model
        self._init_tokenizer()
        
        # Log ignored parameters for transparency
        logger.info(f"OpenAISampler initialized with model: {self.model_name}")
        logger.debug(f"Ignored parameters: tensor_parallel_size, gpu_memory_utilization, trust_remote_code, visible_devices")
    
    def _map_model_name(self, model_name: str) -> str:
        """
        Map common model names to OpenAI model names.
        Override this method to add custom mappings.
        """
        # Updated list of OpenAI models (including GPT-5 family)
        openai_models = [
            # GPT-5 family
            "gpt-5.1", "gpt-5", "gpt-5-mini", "gpt-5-nano",
            "gpt-5.1-chat-latest", "gpt-5-chat-latest", 
            "gpt-5.1-codex", "gpt-5-codex", "gpt-5-pro",
            # GPT-4.1 family  
            "gpt-4.1", "gpt-4.1-mini", "gpt-4.1-nano",
            # GPT-4o family
            "gpt-4o", "gpt-4o-2024-05-13", "gpt-4o-mini",
            "gpt-realtime", "gpt-realtime-mini",
            "gpt-4o-realtime-preview", "gpt-4o-mini-realtime-preview",
            # Legacy models
            "gpt-4-turbo", "gpt-4", "gpt-3.5-turbo",
            "o1-preview", "o1-mini", "o3-mini"
        ]
        
        # Check if it's already an OpenAI model name
        model_lower = model_name.lower()
        if model_lower in openai_models:
            return model_name
        else:
            logger.warning(f"Model {model_name} is not an OpenAI model. Using as-is.")
            return model_name
            # if model in model_lower or model_lower == model:
            #     return model
        
        # Default mappings for common patterns
        # if "llama" in model_lower:
        #     logger.warning(f"Model {model_name} appears to be a Llama model. Using gpt-4o-mini as fallback.")
        #     return "gpt-4o-mini"
        # elif "mistral" in model_lower:
        #     logger.warning(f"Model {model_name} appears to be a Mistral model. Using gpt-4o-mini as fallback.")
        #     return "gpt-4o-mini"
        # elif "claude" in model_lower:
        #     logger.warning(f"Model {model_name} appears to be a Claude model. Using gpt-4o-mini as fallback.")
        #     return "gpt-4o-mini"
        
        # # If we can't map it, assume it's a valid OpenAI model name
        # logger.info(f"Using model name as-is: {model_name}")
        # return model_name
    
    def _init_tokenizer(self):
        """Initialize the appropriate tokenizer for the model."""
        try:
            # Try to get the encoding for the specific model
            if "gpt-5" in self.model_name:
                # GPT-5 family likely uses the same encoding as GPT-4o
                self.encoding = tiktoken.get_encoding("o200k_base")
            elif "gpt-4o" in self.model_name or "gpt-realtime" in self.model_name:
                self.encoding = tiktoken.get_encoding("o200k_base")
            elif "gpt-4" in self.model_name or "gpt-3.5" in self.model_name:
                self.encoding = tiktoken.get_encoding("cl100k_base")
            elif "o1" in self.model_name or "o3" in self.model_name:
                self.encoding = tiktoken.get_encoding("o200k_base")
            else:
                # Default to o200k_base for newer models
                self.encoding = tiktoken.get_encoding("o200k_base")
        except Exception as e:
            logger.warning(f"Could not initialize tokenizer: {e}. Token counting will be approximate.")
            self.encoding = None
    
    def _token_len(self, text: str) -> int:
        """Get the token length of a text string."""
        if self.encoding:
            return len(self.encoding.encode(text))
        else:
            # Rough approximation if tokenizer not available
            return len(text.split()) * 1.3
    
    def _truncate_prompt(self, prompt: str, max_prompt_tokens: int) -> str:
        """Truncate prompt to fit within token limits."""
        if self.encoding:
            tokens = self.encoding.encode(prompt)
            if len(tokens) > max_prompt_tokens:
                tokens = tokens[:max_prompt_tokens]
                return self.encoding.decode(tokens)
        else:
            # Rough character-based truncation
            estimated_chars = int(max_prompt_tokens * 4)  # ~4 chars per token
            return prompt[:estimated_chars]
        return prompt
    
    def sample(self, prompt: str, max_tokens: int = None, n: int = None,
               top_p: float = None, temperature: float = None, 
               override_client=None) -> List[RequestOutput]:
        """
        Generate samples using OpenAI responses API, returning VLLM-compatible format.
        """
        client = override_client or self.client
        
        # Truncate prompt if necessary
        prompt = self._truncate_prompt(prompt, self.max_prompt_tokens)
        
        # Set defaults
        if max_tokens is None:
            input_len = self._token_len(prompt)
            max_tokens = min(self.max_tokens - input_len - BUFFER_TOKENS, TOTAL_MAX_TOKENS)
            max_tokens = max(1, max_tokens)  # Ensure positive
        
        if n is None:
            n = self.n
        if top_p is None:
            top_p = self.top_p
        if temperature is None:
            temperature = self.temperature
        
        # Prepare response parameters for new responses API
        input = [{
            "role": "system",
            "content": self.system_prompt
        },
        {
            "role": "user",
            "content": prompt
        }
    ]
        # response_params = {
        #     # "instructions": self.system_prompt,
        #     "model": self.model_name,
        #     "input": input,  # Changed from "prompt" to "input"
        #     # "max_output_tokens": max_tokens,  # Changed from "max_tokens"
        #     "text_format": DecompiledOutputResponse,
        #     # "temperature": temperature,
        # }
        
        # Add stop sequences if provided
        # if self.stop_sequences:
        #     response_params["stop"] = self.stop_sequences
        
        # Only add top_p if it's not 1.0 (OpenAI default)
        # if top_p is not None and top_p != 1.0:
        #     response_params["top_p"] = top_p
        
        # Note: The 'n' parameter is deprecated in responses API
        # Instead, we'll call the API multiple times
        
        max_retries = 3
        all_outputs = []
        
        # Generate n responses by calling the API n times
        for sample_idx in range(n):
            for attempt in range(max_retries):
                try:
                    # Use new responses API
                    # response = client.responses.create(**response_params)
                    response = client.responses.parse(
                        model=self.model_name,
                        input=input,
                        text_format=DecompiledOutputResponse,
                    )
                    
                    # import pdb; pdb.set_trace()
                    # Convert OpenAI response to VLLM format
                    for item in response.output:
                        
                        # import pdb; pdb.set_trace()
                        # Handle different output types in the new API
                        if hasattr(item, 'type') and item.type == 'message':
                            text = item.content[0].text 
                            parsed = json.loads(text)
                            text = parsed["executable_c_code"]
                        elif  hasattr(item, 'type') and item.type == 'reasoning':
                            continue
                        else: 
                            text = str(item)
                            print(f"Warning: Unexpected item style: {item}")
                        # elif hasattr(item, 'text') and (hasattr(item, 'type') and item.type != 'reasoning'): 
                        #     text = item.text
                        # else:
                        #     text = str(item)
                        
                        completion_output = CompletionOutput(
                            index=len(all_outputs),  # Use global index across all samples
                            text=text,
                            finish_reason=getattr(item, 'finish_reason', 'stop'),
                            logprobs=item.logprobs.to_dict() if hasattr(item, 'logprobs') and item.logprobs else None
                        )
                        all_outputs.append(completion_output)
                    
                    # Break out of retry loop if successful
                    break
                    
                except Exception as e:
                    if attempt == max_retries - 1:
                        logger.error(f"OpenAI API error after {max_retries} attempts for sample {sample_idx + 1}/{n}: {e}")
                        raise
                    
                    wait_time = 2 ** attempt
                    logger.warning(f"OpenAI API error (attempt {attempt + 1}/{max_retries}) for sample {sample_idx + 1}/{n}: {e}. Retrying in {wait_time}s...")
                    time.sleep(wait_time)
        
        # Return list with single RequestOutput to match VLLM behavior
        return [RequestOutput(
            prompt=prompt,
            outputs=all_outputs
        )]
    
    def sample_batch(self, prompts: List[str], max_tokens: int = None, n: int = None,
                     top_p: float = None, temperature: float = None, 
                     override_client=None) -> List[RequestOutput]:
        """
        Generate samples for multiple prompts.
        Note: OpenAI doesn't support true batching in the completions API,
        so we process sequentially.
        """
        results = []
        
        for prompt in prompts:
            result = self.sample(prompt, max_tokens, n, top_p, temperature, override_client)
            results.extend(result)
        
        return results
    
    def cleanup(self):
        """
        Cleanup method for compatibility with VLLM interface.
        OpenAI client doesn't need explicit cleanup, but we'll close any connections.
        """
        if hasattr(self, 'client') and self.client:
            # Close the client's HTTP connection if it exists
            if hasattr(self.client, '_client'):
                try:
                    self.client._client.close()
                except:
                    pass
            self.client = None
        
        if hasattr(self, 'encoding'):
            self.encoding = None
        
        logger.info("OpenAISampler cleaned up")
    
    def __del__(self):
        """Cleanup on deletion."""
        try:
            self.cleanup()
        except:
            pass
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.cleanup()


class OpenAIChatSampler(OpenAISampler):
    """
    OpenAI Chat API sampler that uses the responses.create() endpoint with instructions.
    This is the recommended approach for GPT-3.5-turbo, GPT-4, and newer models.
    """
    
    def __init__(self, *args, system_prompt: str = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.system_prompt = system_prompt or "You are a helpful assistant."
    
    def sample(self, prompt: str, max_tokens: int = None, n: int = None,
               top_p: float = None, temperature: float = None, 
               override_client=None) -> List[RequestOutput]:
        """
        Generate samples using OpenAI responses API with instructions, returning VLLM-compatible format.
        """
        client = override_client or self.client
        
        # Truncate prompt if necessary
        prompt = self._truncate_prompt(prompt, self.max_prompt_tokens)
        
        # Set defaults
        if max_tokens is None:
            input_len = self._token_len(prompt)
            max_tokens = min(self.max_tokens - input_len - BUFFER_TOKENS, 4096)
            max_tokens = max(1, max_tokens)
        
        if n is None:
            n = self.n
        if top_p is None:
            top_p = self.top_p
        if temperature is None:
            temperature = self.temperature
        
        # Prepare response parameters for new responses API
        response_params = {
            "model": self.model_name,
            "input": prompt,  # Changed from "messages" to "input"
            "instructions": self.system_prompt,  # System message now goes in instructions
            "max_output_tokens": max_tokens,  # Changed from "max_tokens"
            # "temperature": temperature,
        }
        
        # Add stop sequences if provided
        if self.stop_sequences:
            response_params["stop"] = self.stop_sequences
        
        # Only add top_p if it's not 1.0 (OpenAI default)
        if top_p is not None and top_p != 1.0:
            response_params["top_p"] = top_p
        
        # Note: The 'n' parameter is deprecated in responses API
        # Instead, we'll call the API multiple times
        
        max_retries = 3
        all_outputs = []
        
        # Generate n responses by calling the API n times
        for sample_idx in range(n):
            for attempt in range(max_retries):
                try:
                    # Use new responses API
                    response = client.responses.create(**response_params)
                    
                    # Convert OpenAI response to VLLM format
                    for item in response.output:
                        # Handle different output types in the new API
                        if hasattr(item, 'type') and item.type == 'message':
                            text = item.content if hasattr(item, 'content') else ""
                        elif hasattr(item, 'text'):
                            text = item.text
                        else:
                            text = str(item)
                        
                        completion_output = CompletionOutput(
                            index=len(all_outputs),  # Use global index across all samples
                            text=text,
                            finish_reason=getattr(item, 'finish_reason', 'stop')
                        )
                        all_outputs.append(completion_output)
                    
                    # Break out of retry loop if successful
                    break
                    
                except Exception as e:
                    if attempt == max_retries - 1:
                        logger.error(f"OpenAI Chat API error after {max_retries} attempts for sample {sample_idx + 1}/{n}: {e}")
                        raise
                    
                    wait_time = 2 ** attempt
                    logger.warning(f"OpenAI Chat API error (attempt {attempt + 1}/{max_retries}) for sample {sample_idx + 1}/{n}: {e}. Retrying in {wait_time}s...")
                    time.sleep(wait_time)
        
        # Return list with single RequestOutput to match VLLM behavior
        return [RequestOutput(
            prompt=prompt,
            outputs=all_outputs
        )]