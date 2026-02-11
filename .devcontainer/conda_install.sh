# First, cleanup any partial Anaconda installation
rm -rf ~/anaconda3

# Set locale to avoid Unicode issues
export LC_ALL=C.UTF-8
export LANG=C.UTF-8

# Download and install Miniconda
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh
bash ~/miniconda.sh -b -p ~/miniconda
rm ~/miniconda.sh

# Add Miniconda to PATH
echo 'export PATH="$HOME/miniconda/bin:$PATH"' >> ~/.bashrc
export PATH="$HOME/miniconda/bin:$PATH"

# Initialize conda for your shell
eval "$(~/miniconda/bin/conda shell.bash hook)"
conda init bash
source ~/.bashrc

# Create Python 3.11 environment (matches text-generation-launcher requirements)
conda create -n ai_research python=3.11 -y

# Install compiler toolchain FIRST (prevents vLLM compilation errors)
conda install gcc_linux-64 gxx_linux-64 -c conda-forge -y


# Activate environment
eval "$(~/miniconda/bin/conda shell.bash hook)"
conda activate ai_research

# Install PyTorch with GPU support
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y



# # Install NVML library matching your driver (prevents NVML version mismatch)
# pip install nvidia-ml-py==12.560.30

# Install Hugging Face and basic AI research libraries
pip install vllm
# pip install "transformers<4.54.0"
pip install transformers
pip install datasets tokenizers accelerate wandb trl
pip install scikit-learn pandas matplotlib jupyter jupyterlab
pip install ipykernel
pip install evaluate sentencepiece sacremoses
pip install bitsandbytes deepspeed peft optimum
pip install einops
pip install nltk spacy
python -m spacy download en_core_web_sm
pip install wandb mlflow
pip install tqdm requests pillow ipywidgets zstandard
pip install editdistance datasets pytest joblib vllm gpustat


# Fix NVML symlink (add this at the end)
# sudo rm -f /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1
# sudo ln -s libnvidia-ml.so.560.35.05 /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1

python -m ipykernel install --user --name=ai_research --display-name="Python (ai_research)"

# Install packages available via conda (from conda-forge for better availability)
conda install -c nvidia cuda-toolkit 
conda install -y -c conda-forge \
    black \
    jupyter \
    ipykernel \
    ipywidgets \
    pandas \
    matplotlib \
    seaborn \
    scikit-learn \
    scipy \
    nltk \
    spacy \
    pillow \
    tqdm \
    requests \
    hjson \
    pyyaml \
    python-dotenv \
    editdistance \
    zstandard \
    lz4 \
    msgpack \
    pytest \
    aiohttp \
    sqlalchemy \
    fastapi \
    uvicorn \
    gh

# Install pip-only packages (ML/AI packages mostly only available via pip)
pip install opencv-python librosa soundfile
pip install sentencepiece sacremoses
# Note: transformers, accelerate, datasets, tokenizers, wandb already installed above
pip install vllm flash-attn bitsandbytes peft trl optimum einops
pip install mlflow  # wandb already installed above
pip install auto-gptq 
pip install gpustat
pip install tree-sitter-c

# RUN --mount=type=cache,target=/root/.cache/pip \
#     pip install \
#     # Core development tools - essential for container functionality
#     black \
#     jupyter \
#     ipykernel \
#     ipywidgets \
#     # Project-specific tool for decompilation research
#     ghidrecomp
pip install ghidrecomp 
pip install ipykernel ipywidgets black jupyter
pip install numpy==2.2.6

# Install packages that were removed from Dockerfile
pip install hf_xet  # Hugging Face XET (try pip first)
pip install ghidrecomp
pip install flash-attn
pip install nvidia-ml-py
pip install autotrain-advanced
pip install hexdump2 frontmatter gradio
pip install tree-sitter tree-sitter-c
pip install tree-sitter-python
pip install z3-solver
pip install rank-bm25
pip install bm25s

# add llvm 19 for the byte distance evaluation
wget https://apt.llvm.org/llvm.sh
chmod +x llvm.sh
sudo ./llvm.sh 19
cd /workspaces/decompile_search
git submodule update --init --recursive

cd /workspaces/decompile_search/src/idioms/
git clone https://github.com/squaresLab/codealign.git
cd codealign
pip install .
cd ..
pip install -e .
cd /workspaces/decompile_search
 
# add pythonpath to bashrc
echo 'export PYTHONPATH=/workspaces/decompile_search:/workspaces/decompile_search/src/idioms:$PYTHONPATH' >> ~/.bashrc
echo "conda activate ai_research" >> ~/.bashrc
source ~/.bashrc


# deepspeed already installed above (line 47) but may fail due to CUDA issues 