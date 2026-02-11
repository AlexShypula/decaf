# Use a specific version of the Hugging Face Transformers PyTorch GPU image
# This ensures stability and reproducibility
FROM huggingface/transformers-pytorch-gpu@sha256:8b2a367f318ab9ae2ba40c32f5f3f703fe20a0714085becfbf0ccec837d73aaf
# FROM ghcr.io/huggingface/text-generation-inference:sha-5e747f4

# Set working directory
WORKDIR /workspaces/decompile_search

# Cache stuff
RUN rm -f /etc/apt/apt.conf.d/docker-clean

# Install system dependencies including build tools, development packages, and basic utilities
RUN --mount=type=cache,target=/var/cache/apt \
    apt-get update && apt-get install -y --no-install-recommends \
    # Build tools and development
    build-essential \
    gcc \
    g++ \
    gdb \
    cmake \
    make \
    pkg-config \
    clang-format \
    # Version control and network tools
    git \
    git-lfs \
    curl \
    wget \
    ca-certificates \
    software-properties-common \
    # Archive and compression tools
    unzip \
    zip \
    tar \
    gzip \
    bzip2 \
    xz-utils \
    # Basic Linux utilities
    file \
    tree \
    htop \
    less \
    gawk \
    mlocate \
    man-db \
    manpages \
    vim \
    nano \
    # System utilities
    procps \
    psmisc \
    lsof \
    strace \
    # Terminal and shell utilities
    tmux \
    screen \
    bash-completion \
    # Development libraries
    libncurses5-dev \
    libncursesw5-dev \
    libreadline-dev \
    libxtst6 \
    # JSON processing
    jq \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*


# python3-pip \

# Create symlinks for python and pip to ensure they're in PATH
# RUN ln -sf /usr/bin/python3 /usr/bin/python && \
#     ln -sf /usr/bin/pip3 /usr/bin/pip

# Install Eclipse Temurin JDK 21 (recommended by NSA for Ghidra)
RUN apt-get update && \
    apt-get install -y wget apt-transport-https gpg && \
    # Download and add Eclipse Adoptium GPG key
    wget -qO - https://packages.adoptium.net/artifactory/api/gpg/key/public | gpg --dearmor | tee /etc/apt/trusted.gpg.d/adoptium.gpg > /dev/null && \
    # Configure Eclipse Adoptium apt repository
    echo "deb https://packages.adoptium.net/artifactory/deb $(awk -F= '/^VERSION_CODENAME/{print$2}' /etc/os-release) main" | tee /etc/apt/sources.list.d/adoptium.list && \
    # Update package list and install Temurin JDK 21
    apt-get update && \
    apt-get install -y temurin-21-jdk && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# # Install any additional Python dependencies you might need
# RUN --mount=type=cache,target=/root/.cache/pip \
#     pip install \
#     # Core development tools - essential for container functionality
#     black \
#     jupyter \
#     ipykernel \
#     ipywidgets \
#     # Project-specific tool for decompilation research
#     ghidrecomp

# Set environment variables if needed
# ENV PYTHONPATH=/workspace:${PYTHONPATH}
# Set JAVA_HOME environment variable for Temurin JDK 21
# ENV JAVA_HOME=/usr/lib/jvm/temurin-21-jdk-amd64

# Download and install Ghidra 11.3.2
RUN --mount=type=cache,target=/var/cache/wget \
    mkdir -p /opt/ghidra && \
    wget -c -O /var/cache/wget/ghidra_11.3.2_PUBLIC_20250415.zip https://github.com/NationalSecurityAgency/ghidra/releases/download/Ghidra_11.3.2_build/ghidra_11.3.2_PUBLIC_20250415.zip && \
    unzip -q /var/cache/wget/ghidra_11.3.2_PUBLIC_20250415.zip -d /opt && \
    mv /opt/ghidra_11.3.2_PUBLIC/* /opt/ghidra/ && \
    rm -rf /opt/ghidra_11.3.2_PUBLIC && \
    chmod +x /opt/ghidra/ghidraRun

ENV GHIDRA_INSTALL_DIR=/opt/ghidra

# Create a non-root user with sudo access (optional but recommended for VSCode devcontainers)
ARG USERNAME=vscode
ARG USER_UID=1000
ARG USER_GID=$USER_UID

# Create the user if it doesn't already exist
RUN if ! id -u $USERNAME > /dev/null 2>&1; then \
    groupadd --gid $USER_GID $USERNAME && \
    useradd -s /bin/bash --uid $USER_UID --gid $USER_GID -m $USERNAME && \
    apt-get update && \
    apt-get install -y sudo && \
    echo $USERNAME ALL=\(root\) NOPASSWD:ALL > /etc/sudoers.d/$USERNAME && \
    chmod 0440 /etc/sudoers.d/$USERNAME; \
    fi

# Set default user (optional)
USER $USERNAME

# CMD will be overridden by devcontainer.json
CMD ["/bin/bash"]