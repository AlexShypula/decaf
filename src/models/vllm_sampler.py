from typing import List, Optional, Dict, Any, Union
from transformers import AutoTokenizer
import gc
import torch
import torch.distributed
import traceback
import time
import requests
import signal
import os
import sys
from openai import OpenAI
import threading
import atexit
import random
import string
import subprocess
from dataclasses import dataclass
import openai
import httpx
import logging
import dotenv
dotenv.load_dotenv('/workspaces/decompile_search/.dotenv')

logger = logging.getLogger(__name__)

# VLLM_USE_V1=0
# This may help prevent server errors we've experiences with the V1 server hanging/not processing requests
# os.environ["VLLM_USE_V1"] = "0"
# os.environ["VLLM_ENGINE_ITERATION_TIMEOUT_S"] = "10"

# Working PATH from the launcher discovery
WORKING_PATH = "/usr/src/.venv/bin:/root/.local/share/uv/python/cpython-3.11.11-linux-x86_64-gnu/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

BUFFER_TOKENS = 32

# BPE tokenizers (GPT-2-style byte-level BPE used by LLaMA/DeepSeek/etc.) represent
# a leading space as Ġ (U+0120) and a newline as Ċ (U+010A).  Newer VLLM versions
# stopped auto-converting these in .text for some tokenizer configurations, so we
# clean them up explicitly.
_BPE_SPACE = "\u0120"   # Ġ
_BPE_NEWLINE = "\u010A" # Ċ

def clean_vllm_output_text(text: str) -> str:
    """Replace raw BPE token artifacts in VLLM output with their real characters."""
    if _BPE_SPACE in text or _BPE_NEWLINE in text:
        text = text.replace(_BPE_SPACE, " ").replace(_BPE_NEWLINE, "\n")
    return text


@dataclass
class CompletionOutput:
    """Compatibility class to match VLLM's CompletionOutput structure."""
    index: int
    text: str
    token_ids: Optional[List[int]] = None
    cumulative_logprob: Optional[float] = None
    logprobs: Optional[Dict] = None
    finish_reason: Optional[str] = None
    stop_reason: Optional[str] = None

@dataclass
class RequestOutput:
    """Compatibility class to match VLLM's RequestOutput structure."""
    prompt: str
    outputs: List[CompletionOutput]
    request_id: Optional[str] = None
    finished: bool = True

class VLLMSampler:
    single_bos_truncation = False  # added for artifact evaluation: False = paper runs (prompt keeps the BOS text, vLLM adds a second BOS); True = truncation from 65f13cfa (one BOS)
    def __init__(self, model_name: str, 
                 tensor_parallel_size: int = 1, 
                 max_model_len: int = 4096, 
                 gpu_memory_utilization: float = 0.9, 
                 trust_remote_code: bool = True, 
                 n: int = 5, 
                 top_p: float = 1.0, 
                 temperature: float = 1.0, 
                 stop_sequences: List[str] = None, 
                 max_tokens: int = 4096, 
                 visible_devices: Union[List[int], str] = None, 
                 timeout: int = 15): 
        self.load_model(model_name, tensor_parallel_size, max_model_len, gpu_memory_utilization, trust_remote_code)
        self.n = n
        self.top_p = top_p
        self.temperature = temperature
        self.stop_sequences = stop_sequences
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_prompt_tokens = max_model_len // 2
        
    def _token_len(self, text: str) -> int:
        return len(self.tokenizer.encode(text))
    
    def load_model(self, model_name: str, tensor_parallel_size: int = 1, max_model_len: int = 4096, gpu_memory_utilization: float = 0.9, trust_remote_code: bool = True):
        from vllm import LLM
        try:
            # Clean up any existing model first
            if hasattr(self, 'llm') and self.llm is not None:
                self.cleanup()
                
            # Initialize with additional stability parameters
            self.llm = LLM(
                model=model_name, 
                tensor_parallel_size=tensor_parallel_size, 
                # max_seq_len_to_capture=max_model_len,
                max_model_len=max_model_len, 
                gpu_memory_utilization=gpu_memory_utilization, 
                trust_remote_code=trust_remote_code,
                # Add stability parameters
                disable_log_stats=True,  # Reduce logging overhead
                enable_prefix_caching=False,  # Disable caching to avoid threading issues
            )
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        except Exception as e:
            print(f"Error loading model {model_name}: {e}")
            traceback.print_exc()
            raise
    
    
    def _truncate_prompt(self, prompt: str, max_prompt_tokens: int) -> str:
        if not self.single_bos_truncation:
            return self.tokenizer.decode(self.tokenizer.encode(prompt)[:max_prompt_tokens])
        tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
        if len(tokens) <= max_prompt_tokens:
            return prompt
        return self.tokenizer.decode(tokens[:max_prompt_tokens], skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def sample(self, prompt: str, max_tokens: int = None, n: int = None, top_p: float = None, temperature: float = None, override_client = None) -> str:
        if self.llm is None:
            raise ValueError("LLM is not initialized, you may have called cleanup() and then called sample() without calling load_model()")
        prompt = self._truncate_prompt(prompt, self.max_prompt_tokens)
        
        if max_tokens is None:
            input_len = self._token_len(prompt)
            max_tokens = int(self.max_tokens - input_len - BUFFER_TOKENS)
            
        if n is None:
            n = self.n
        if top_p is None:
            top_p = self.top_p
        if temperature is None:
            temperature = self.temperature
            
        from vllm import SamplingParams
        sampling_params = SamplingParams(n=n, top_p=top_p, temperature=temperature, max_tokens=max_tokens)
         # # Handle None values for sampling params
        # sampling_params_kwargs = {
        #     'n': n,
        #     'temperature': temperature,
        #     'max_tokens': max_tokens
        # }
        # if top_p is not None:
        #     sampling_params_kwargs['top_p'] = top_p
            
        # sampling_params = SamplingParams(**sampling_params_kwargs)
        outputs = self.llm.generate(prompt, sampling_params)
        return outputs
    
    def sample_batch(self, prompts: List[str], max_tokens: int = None, n: int = None, 
                     top_p: float = None, temperature: float = None, override_client = None) -> List[str]:
        if self.llm is None:
            raise ValueError("LLM is not initialized, you may have called cleanup() and then called sample_batch() without calling load_model()")
        prompts = [self._truncate_prompt(prompt, self.max_prompt_tokens) for prompt in prompts]
        
        if max_tokens is None:
            input_len = max([self._token_len(prompt) for prompt in prompts])
            # for some reason got floats 
            max_tokens = int(self.max_tokens - input_len - BUFFER_TOKENS)
            if max_tokens < 0:
                raise ValueError(f"Max tokens is too small for the input data. the max input length is {input_len} tokens, and we had max_tokens {self.max_tokens} tokens = self.max_tokens {self.max_tokens} - input_len {input_len} - BUFFER_TOKENS {BUFFER_TOKENS}")
            
        if n is None:
            n = self.n
        if top_p is None:
            top_p = self.top_p
        if temperature is None:
            temperature = self.temperature
            
        from vllm import SamplingParams
        sampling_params = SamplingParams(n=n, top_p=top_p, temperature=temperature, max_tokens=max_tokens, logprobs=1)
               # Handle None values for sampling params
        # sampling_params_kwargs = {
        #     'n': n,
        #     'temperature': temperature,
        #     'max_tokens': max_tokens
        # }
        # if top_p is not None:
        #     sampling_params_kwargs['top_p'] = top_p
            
        # sampling_params = SamplingParams(**sampling_params_kwargs)
        outputs = self.llm.generate(prompts, sampling_params)
        return outputs
        
    def cleanup(self):
        del self.llm
        del self.tokenizer
        self.llm = None
        self.tokenizer = None
        try: 
            gc.collect()
            torch.cuda.empty_cache()
            # torch.distributed.destroy_process_group()
            
        except Exception as e:
            traceback.print_exc()



BUFFER_TOKENS = 32

@dataclass
class TokenLogprob:
    """Stands in for vllm's Logprob (.logprob, .decoded_token) in remote outputs."""
    logprob: float
    decoded_token: str


class VLLMSamplerRemoteEndpoint(VLLMSampler):
    # Added for artifact evaluation: send generation to a hosted vLLM server so no local GPU is needed.
    def __init__(self, remote_endpoint: str, **kwargs):
        self.remote_endpoint = remote_endpoint
        super().__init__(**kwargs)

    def load_model(self, model_name: str, tensor_parallel_size: int = 1, max_model_len: int = 4096, gpu_memory_utilization: float = 0.9, trust_remote_code: bool = True):
        self.model_name = model_name
        self.llm = OpenAI(base_url=self.remote_endpoint, api_key=os.environ["REMOTE_ENDPOINT_API_KEY"], timeout=600)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    def _complete(self, prompt: str, n: int, top_p: float, temperature: float, max_tokens: int) -> RequestOutput:
        # no stop sequences: local mode never passed them either
        resp = self.llm.completions.create(model=self.model_name, prompt=prompt, n=n, top_p=top_p, temperature=temperature,
                                           max_tokens=max_tokens, logprobs=1,
                                           extra_body={"return_tokens_as_token_ids": True})
        outputs = []
        for c in sorted(resp.choices, key=lambda c: c.index):
            token_ids = [int(t.split(":", 1)[1]) for t in c.logprobs.tokens]
            logprobs = [{tid: TokenLogprob(lp, self.tokenizer.decode([tid]))}
                        for tid, lp in zip(token_ids, c.logprobs.token_logprobs)]
            outputs.append(CompletionOutput(index=c.index, text=c.text, token_ids=token_ids, logprobs=logprobs,
                                            cumulative_logprob=sum(c.logprobs.token_logprobs), finish_reason=c.finish_reason))
        return RequestOutput(prompt=prompt, outputs=outputs)

    def sample_batch(self, prompts: List[str], max_tokens: int = None, n: int = None,
                     top_p: float = None, temperature: float = None, override_client = None) -> List[RequestOutput]:
        # same truncation and batch-wide max_tokens as VLLMSampler.sample_batch
        prompts = [self._truncate_prompt(prompt, self.max_prompt_tokens) for prompt in prompts]
        if max_tokens is None:
            input_len = max([self._token_len(prompt) for prompt in prompts])
            max_tokens = int(self.max_tokens - input_len - BUFFER_TOKENS)
            if max_tokens < 0:
                raise ValueError(f"Max tokens is too small for the input data. the max input length is {input_len} tokens, and we had max_tokens {self.max_tokens} tokens")
        n = self.n if n is None else n
        top_p = self.top_p if top_p is None else top_p
        temperature = self.temperature if temperature is None else temperature
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=8) as pool:
            return list(pool.map(lambda p: self._complete(p, n, top_p, temperature, max_tokens), prompts))

    def cleanup(self):
        self.llm = None
        self.tokenizer = None


class VLLMSamplerClientServer:
    def __init__(self, model_name: str, 
                 tensor_parallel_size: int = 1,
                 max_model_len: int = 4096,
                 gpu_memory_utilization: float = 0.9,
                 trust_remote_code: bool = True,
                 n: int = 5,
                 top_p: float = None,
                 temperature: float = 1.0,
                 stop_sequences: List[str] = None,
                 max_tokens: int = 4096,
                 port: int = None,
                 api_key: str = None,
                 startup_timeout: int = 300,
                 quantize: str = None,
                 max_concurrent_requests: int = 6,
                 sharded: bool = None, 
                 visible_devices: Union[List[int], str] = None, 
                 prometheus_port: int = None, 
                 log_dir: str = None, 
                 timeout: int = 30):
        
        self.model_name = model_name
        self.tensor_parallel_size = tensor_parallel_size
        self.max_model_len = max_model_len
        self.gpu_memory_utilization = gpu_memory_utilization
        self.trust_remote_code = trust_remote_code
        self.n = n
        self.top_p = top_p
        self.temperature = temperature
        self.stop_sequences = stop_sequences or []
        self.max_tokens = max_tokens
        self.startup_timeout = startup_timeout
        self.quantize = quantize
        self.max_concurrent_requests = max_concurrent_requests
        self.sharded = sharded
        if isinstance(visible_devices, list):
            self.visible_devices = ','.join(str(device) for device in visible_devices)
        else:
            self.visible_devices = visible_devices
        self.log_dir = log_dir
        # Generate random port if not specified
        self.port = port or random.randint(8000, 9000)
        self.prometheus_port = prometheus_port or self.port + 1
        self.timeout = timeout
        # Generate random API key if not specified
        self.api_key = api_key or ''.join(random.choices(string.ascii_letters + string.digits, k=20))
        
        self.base_url = f"http://localhost:{self.port}/v1"
        self.server_process = None
        self.client = None
        
        self.max_prompt_tokens = max_model_len // 2
        
        
         
        self._cleanup_called = False
        
        # Register signal handlers and atexit for this instance
        signal.signal(signal.SIGINT, self._signal_handler)   # Ctrl+C
        signal.signal(signal.SIGTERM, self._signal_handler)  # Termination
        atexit.register(self.cleanup)
        
        # Start the server
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.start_server()
        self.init_client()
        
    def make_client(self):
        return OpenAI(
            base_url=self.base_url,
            api_key=self.api_key, 
            timeout=self.timeout, 
            max_retries=10,  # Reduce retries
            http_client=httpx.Client(
                limits=httpx.Limits(max_connections=10, max_keepalive_connections=5)
            )
        )
        
    def init_client(self):
        self.client = self.make_client()
        
    def del_client(self):
        del self.client
        self.client = None
    
    def start_server(self):
        """Start the text-generation-launcher server using sudo command."""
        # Build the launcher command arguments
        launcher_args = [
            "--model-id", self.model_name,
            "--port", str(self.port),
            "--prometheus-port", str(self.prometheus_port),
            "--payload-limit", str(4000000), 
            "--num-shard", str(self.tensor_parallel_size),  # Use num-shard instead of tensor-parallel-size
            # "--max-model-len", str(self.max_model_len),
            # Max-total-tokens seems to be buggy in the newest TGI version
            # "--max-total-tokens", str(self.max_model_len),
            "--cuda-memory-fraction", str(self.gpu_memory_utilization),
            # "--gpu-memory-utilization", str(self.gpu_memory_utilization),
            "--max-concurrent-requests", str(256), # 256 is the max supported by the server
            "--max-best-of", str(max(self.n, 2)),  # Set max-best-of to at least N, minimum 2 
        ]
        
        # Add optional arguments
        if self.trust_remote_code:
            launcher_args.append("--trust-remote-code")
            
        if self.quantize is not None:
            launcher_args.extend(["--quantize", self.quantize])
            
        if self.sharded is not None:
            launcher_args.extend(["--sharded", str(self.sharded).lower()])
        
        # Build the complete sudo command
        cmd = [
            "sudo",
            f"PATH={WORKING_PATH}",
        ]
        
        # Only add CUDA_VISIBLE_DEVICES if it's specified
        if self.visible_devices is not None:
            cmd.append(f"CUDA_VISIBLE_DEVICES={self.visible_devices}")
        
        cmd.extend([
            "/usr/local/bin/text-generation-launcher",
            *launcher_args
        ])
        
        cmd = ' '.join(cmd)
        if self.log_dir is not None:
            logfile = os.path.join(self.log_dir, "launcher.ansi")
            cmd = f"{cmd} 2>&1 | tee {logfile}"
        
        print(f"Starting text-generation-launcher server on port {self.port}...")
        # print(f"Command: {' '.join(cmd)}")
        print(f"Command: {cmd}")
        
        try: 
            # Start the server process
            self.server_process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                preexec_fn=os.setsid,  # Create new process group for clean shutdown, 
                shell=True
            )
            
            # Wait for server to be ready
            self._wait_for_server()
        except Exception as e:
            print(f"Error starting text-generation-launcher server: {e}")
            traceback.print_exc()
            # kill process group
            os.killpg(os.getpgid(self.server_process.pid), signal.SIGKILL)
            self.server_process.wait()
            raise
        
        # Initialize OpenAI client
        # self.client = OpenAI(
        #     base_url=self.base_url,
        #     api_key=self.api_key
        # )
        
        print(f"Text-generation-launcher server ready on port {self.port}")
    
    def _wait_for_server(self):
        """Wait for the server to be ready by monitoring output for 'Connected' message."""
        start_time = time.time()
        server_ready = threading.Event()
        
        # Monitor server output for the "Connected" message
        def monitor_output():
            for line in iter(self.server_process.stdout.readline, ''):
                print(f"[Text-Gen Server] {line.strip()}")
                if "Connected" in line:
                    print("Server is ready - Connected message received!")
                    server_ready.set()
                    return
        
        monitor_thread = threading.Thread(target=monitor_output, daemon=True)
        monitor_thread.start()
        
        # Wait for either the "Connected" message or timeout
        while time.time() - start_time < self.startup_timeout:
            # Check if process is still running
            if self.server_process.poll() is not None:
                raise RuntimeError("Text-generation-launcher process terminated unexpectedly")
            
            # Check if we got the "Connected" message
            if server_ready.wait(timeout=2):
                monitor_thread.join(timeout=1.0)
                return
        
        # If we get here, the server didn't start in time
        self.cleanup()
        raise TimeoutError(f"Text-generation-launcher failed to start within {self.startup_timeout} seconds")
    
    def _token_len(self, text: str) -> int:
        """Estimate token length (rough approximation)."""
        return len(text.split()) * 1.3  # Rough estimate, could be improved
    
    def _truncate_prompt(self, prompt: str, max_prompt_tokens: int) -> str:
        tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
        if len(tokens) <= max_prompt_tokens:
            return prompt
        return self.tokenizer.decode(tokens[:max_prompt_tokens], skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def prepare_prompt_for_tgi(self, prompt: str) -> str:
        return f"{self.tokenizer.bos_token}{prompt}"
    
    def sample(self, prompt: str, max_tokens: int = None, n: int = None, 
               top_p: float = None, temperature: float = None, override_client = None):
        """Generate samples using the vLLM server."""
        _client = override_client or self.client
    
        if _client is None:
            raise ValueError("Server is not running. Call start_server() first.")
        
        # Truncate prompt if necessary
        prompt = self._truncate_prompt(prompt, self.max_prompt_tokens)
        prompt = self.prepare_prompt_for_tgi(prompt)
        
        # Set defaults
        if max_tokens is None:
            input_len = self._token_len(prompt)
            max_tokens = int(self.max_tokens - input_len - BUFFER_TOKENS)
            
        if n is None:
            n = self.n
        if top_p is None:
            top_p = self.top_p
        if temperature is None:
            temperature = self.temperature
            
        max_retries = 5
        base_delay = 0.5
        
        # Collect all outputs from iterative n=1 calls
        all_outputs = []
        
        # Iteratively sample n times with n=1 to work around server issues
        for sample_idx in range(n):
            for attempt in range(max_retries):
                try:
                    response = _client.completions.create(
                        model=self.model_name,
                        prompt=prompt,
                        max_tokens=max_tokens,
                        n=1,  # Always use n=1 for individual calls
                        temperature=temperature,
                        top_p=top_p,
                        stop=self.stop_sequences if self.stop_sequences else None, 
                        # add_special_tokens=True
                        
                    )
                    
                    # Create CompletionOutput object for this sample
                    if response.choices:
                        choice = response.choices[0]  # Should only be one choice since n=1
                        completion_output = CompletionOutput(
                            index=sample_idx,  # Use the overall sample index
                            text=choice.text,
                            finish_reason=choice.finish_reason
                        )
                        all_outputs.append(completion_output)
                    
                    # Break out of retry loop on success
                    break
                    
                except (openai.APIConnectionError, openai.APIError, openai.APITimeoutError, requests.exceptions.RequestException) as e:
                    if attempt == max_retries - 1:
                        print(f"Error during sampling (sample {sample_idx + 1}/{n}) after {max_retries} attempts: {e}")
                        traceback.print_exc()
                        raise
                    
                    # Exponential backoff: delay = base_delay * (2 ^ attempt)
                    delay = base_delay * (2 ** attempt)
                    print(f"Sample {sample_idx + 1}/{n}, attempt {attempt + 1} failed: {e}. Retrying in {delay} seconds...")
                    time.sleep(delay)
                    
                except Exception as e:
                    print(f"Error during sampling (sample {sample_idx + 1}/{n}): {e}")
                    raise
        
        # Return list with single RequestOutput object to match original VLLM behavior
        return [RequestOutput(
            prompt=prompt,
            outputs=all_outputs
        )]
    
    def sample_batch(self, prompts: List[str], max_tokens: int = None, n: int = None,
                    top_p: float = None, temperature: float = None, override_client = None):
        """Generate samples for multiple prompts."""
        results = []
        
        for prompt in prompts:
            result = self.sample(prompt, max_tokens, n, top_p, temperature, override_client)
            results.extend(result)  # result is a list, so extend instead of append
        
        return results
    
    # def chat_completion(self, messages: List[Dict[str, str]], max_tokens: int = None,
    #                    n: int = None, top_p: float = None, temperature: float = None) -> List[str]:
    #     """Generate chat completions using the chat API."""
    #     if self.client is None:
    #         raise ValueError("Server is not running. Call start_server() first.")
        
    #     # Set defaults
    #     if max_tokens is None:
    #         max_tokens = self.max_tokens
    #     if n is None:
    #         n = self.n
    #     if top_p is None:
    #         top_p = self.top_p
    #     if temperature is None:
    #         temperature = self.temperature
        
    #     try:
    #         response = self.client.chat.completions.create(
    #             model=self.model_name,
    #             messages=messages,
    #             max_tokens=max_tokens,
    #             n=n,
    #             temperature=temperature,
    #             top_p=top_p,
    #             stop=self.stop_sequences if self.stop_sequences else None
    #         )
            
    #         return [choice.message.content for choice in response.choices]
            
    #     except Exception as e:
    #         print(f"Error during chat completion: {e}")
    #         raise
    
    def is_server_running(self) -> bool:
        """Check if the server is still running."""
        if self.server_process is None:
            return False
        
        # Check if process is still alive
        if self.server_process.poll() is not None:
            return False
        
        # Try to make a simple request to check if server is responding
        return self.check_server_health() 
        
        
    def check_server_health(self):
        try:
            return self.get_server_response() == 200
        except requests.exceptions.RequestException:
            return False
        
    def get_server_response(self):
        try:
            response = requests.get(f"http://localhost:{self.port}/health", 
                                  timeout=5)
            return response.status_code
        except requests.exceptions.RequestException:
            return -1
    
    def _signal_handler(self, signum, frame):
        """Handle interrupt signals."""
        print(f"\nReceived signal {signum}, cleaning up...")
        self.cleanup()
        sys.exit(0)
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit with cleanup."""
        self.cleanup()
    
    def __del__(self):
        """Destructor cleanup as last resort."""
        if not self._cleanup_called:
            self.cleanup()
    
    def cleanup(self):
        """Clean up the server process."""
        if self._cleanup_called:
            return
            
        self._cleanup_called = True
        
        if self.server_process is not None:
            print("Shutting down text-generation-launcher server...")
            
            try:
                # Send SIGTERM to the process group
                os.killpg(os.getpgid(self.server_process.pid), signal.SIGINT)
                
                # Wait for graceful shutdown
                try:
                    self.server_process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    # Force kill if it doesn't shut down gracefully
                    print("Force killing text-generation-launcher server...")
                    os.killpg(os.getpgid(self.server_process.pid), signal.SIGKILL)
                    self.server_process.wait()
                    
            except (ProcessLookupError, OSError, AttributeError):
                # Process already terminated or doesn't exist
                pass
            
            self.server_process = None
            print("Text-generation-launcher server shut down")
        
        self.client = None
        
        # Clean up monitor thread if it exists
        if hasattr(self, '_monitor_thread') and self._monitor_thread and self._monitor_thread.is_alive():
            # Monitor thread is daemon, so it will be cleaned up automatically
            self._monitor_thread = None

class VLLMSamplerServerClone(VLLMSamplerClientServer):
    def __init__(self, model_name: str, 
                 tensor_parallel_size: int = 1,
                 max_model_len: int = 4096,
                 gpu_memory_utilization: float = 0.9,
                 trust_remote_code: bool = True,
                 n: int = 5,
                 top_p: float = None,
                 temperature: float = 1.0,
                 stop_sequences: List[str] = None,
                 max_tokens: int = 4096,
                 port: int = None,
                 api_key: str = None,
                 startup_timeout: int = 300,
                 quantize: str = None,
                 max_concurrent_requests: int = 6,
                 sharded: bool = None, 
                 visible_devices: Union[List[int], str] = None, 
                 prometheus_port: int = None, 
                 log_dir: str = None, 
                 timeout: int = 15):
        
        # do not start the server, do all other init 
        self.model_name = model_name
        self.tensor_parallel_size = tensor_parallel_size
        self.max_model_len = max_model_len
        self.gpu_memory_utilization = gpu_memory_utilization
        self.trust_remote_code = trust_remote_code
        self.n = n
        self.top_p = top_p
        self.temperature = temperature
        self.stop_sequences = stop_sequences or []
        self.max_tokens = max_tokens
        self.startup_timeout = startup_timeout
        self.quantize = quantize
        self.max_concurrent_requests = max_concurrent_requests
        self.sharded = sharded
        if isinstance(visible_devices, list):
            self.visible_devices = ','.join(str(device) for device in visible_devices)
        else:
            self.visible_devices = visible_devices
        self.log_dir = log_dir
        self.port = port 
        assert self.port is not None, "Port is not set, it is required for the server to be running"
        self.prometheus_port = prometheus_port or self.port + 1
        self.timeout = timeout
        # Generate random API key if not specified
        self.api_key = api_key or ''.join(random.choices(string.ascii_letters + string.digits, k=20))
        
        self.base_url = f"http://localhost:{self.port}/v1"
        self.server_process = None
        self.client = None
        
        self.max_prompt_tokens = max_model_len // 2
        
        
         
        self._cleanup_called = False
        
        # Register signal handlers and atexit for this instance
        # signal.signal(signal.SIGINT, self._signal_handler)   # Ctrl+C
        # signal.signal(signal.SIGTERM, self._signal_handler)  # Termination
        # atexit.register(self.cleanup)
        
        # Start the server
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        self.init_client()
        
        if not (return_value := self.get_server_response()) == 200:
            logger.error(f"Check server health failed: server response {return_value}")
            # raise ValueError(f"Check server health failed: server response {return_value}")
        
        
        
        
        
        