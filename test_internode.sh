set -x
# cd /opt/tiger
# git clone https://github.com/deepseek-ai/DeepEP.git
# cd DeepEP
# git reset a84a248 --hard
# env | grep ARNOLD_WORKER
# echo "==================================================="
# MASTER_PORT_0=$(echo $ARNOLD_WORKER_0_PORT | cut -d ',' -f 1)
# MASTER_ADDR="[${ARNOLD_WORKER_0_HOST}]" MASTER_PORT=${MASTER_PORT_0} WORLD_SIZE=2 RANK=${ARNOLD_ID} python ./tests/test_internode.py

python ./tests/test_intranode.py




# Start from the NVIDIA official image (ubuntu-24.04 + cuda-12.8 + python-3.12)
# https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel-25-03.html
# FROM nvcr.io/nvidia/pytorch:25.03-py3
FROM hub.byted.org/third/pytorch:25.01-py3
LABEL maintainer="gaoziyuan.955@bytedance.com"
# Define environments
ENV MAX_JOBS=32
ENV VLLM_WORKER_MULTIPROC_METHOD=spawn
ENV DEBIAN_FRONTEND=noninteractive
ENV NODE_OPTIONS=""
ENV PIP_ROOT_USER_ACTION=ignore
ENV HF_HUB_ENABLE_HF_TRANSFER="1"
ENV PIP_CONSTRAINT=""
ENV AIOHTTP_NO_EXTENSIONS=1
# Define installation arguments
ARG REGION
ARG APT_SOURCE=http://mirrors.byted.org/ubuntu/
ARG PIP_INDEX=https://bytedpypi.byted.org/simple
# Set proxy
RUN if [ "${REGION}" = "china-north-lf" ]; then \
        export http_proxy="http://sys-proxy-rd-relay.byted.org:8118" && \
        export https_proxy="http://sys-proxy-rd-relay.byted.org:8118" && \
        export no_proxy="byted.org"; \
    fi
# Set timezone
RUN apt-get update && \
    apt-get install -y tzdata && \
    apt-get clean
RUN if [ "${REGION}" = "china-north-lf" ]; then \
        echo "Setting timezone to CST (China Standard Time)..." && \
        ln -sf /usr/share/zoneinfo/Asia/Shanghai /etc/localtime && \
        echo "Asia/Shanghai" > /etc/timezone && \
        dpkg-reconfigure -f noninteractive tzdata; \
    else \
        echo "Setting timezone to UTC..." && \
        ln -sf /usr/share/zoneinfo/Etc/UTC /etc/localtime && \
        echo "Etc/UTC" > /etc/timezone && \
        dpkg-reconfigure -f noninteractive tzdata; \
    fi
# Install systemctl
RUN apt-get update && \
    apt-get install -y -o Dpkg::Options::="--force-confdef" systemd && \
    apt-get clean
# Install tini
RUN apt-get update && \
    apt-get install -y tini && \
    apt-get clean
# Install libxml2
RUN apt-get update && \
    apt-get install -y libxml2 && \
    apt-get clean
# Change pip source
RUN pip config set global.index-url "${PIP_INDEX}" && \
    pip config set global.extra-index-url "${PIP_INDEX}" && \
    pip config set global.no-cache-dir "true" && \
    python -m pip install --upgrade pip
# Uninstall nv-pytorch fork
RUN pip uninstall -y torch torchvision torchaudio \
    pytorch-quantization pytorch-triton torch-tensorrt \
    transformer_engine flash_attn apex megatron-core \
    xgboost opencv grpcio
# Fix cv2
RUN rm -rf /usr/local/lib/python3.11/dist-packages/cv2
# Install torch
RUN pip install --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
# Install flash-attn
RUN pip install --no-cache-dir flash_attn==2.7.4.post1
# Fix packages
RUN pip uninstall -y pynvml nvidia-ml-py && \
    pip install --no-cache-dir --upgrade "nvidia-ml-py>=12.560.30" "fastapi[standard]>=0.115.0" "optree>=0.13.0" "pydantic>=2.9" "grpcio>=1.62.1"
# Install Apex
RUN pip install -v --disable-pip-version-check --no-cache-dir --no-build-isolation --config-settings "--build-option=--cpp_ext" --config-settings "--build-option=--cuda_ext" git+https://github.com/NVIDIA/apex.git
# Install aria2
RUN apt-get update && \
    apt-get install -y aria2 && \
    apt-get clean
# Install DeepEP
# the dependency of IBGDA
RUN ln -s /usr/lib/x86_64-linux-gnu/libmlx5.so.1 /usr/lib/x86_64-linux-gnu/libmlx5.so
# Clone and build deepep and deepep-nvshmem
RUN git clone -b v2.3.1 https://github.com/NVIDIA/gdrcopy.git && \
    git clone https://github.com/deepseek-ai/DeepEP.git  && \
    cd DeepEP && git checkout a84a248
# Prepare nvshmem
RUN wget https://developer.nvidia.com/downloads/assets/secure/nvshmem/nvshmem_src_3.2.5-1.txz && \
    tar -xvf nvshmem_src_3.2.5-1.txz && mv nvshmem_src deepep-nvshmem && \
    cd deepep-nvshmem && git apply ../DeepEP/third-party/nvshmem.patch
    ## Build deepep-nvshmem
RUN apt install -y ninja-build
RUN apt install --upgrade -y cmake
ENV CUDA_HOME=/usr/local/cuda
### Set MPI environment variables. Having errors when not set.
ENV CPATH=/usr/local/mpi/include:$CPATH
ENV LD_LIBRARY_PATH=/usr/local/mpi/lib:$LD_LIBRARY_PATH
ENV LD_LIBRARY_PATH=/usr/local/x86_64-linux-gnu:$LD_LIBRARY_PATH
ENV GDRCOPY_HOME=/workspace/gdrcopy
ENV GDRCOPY_INCLUDE=/workspace/gdrcopy/include
RUN cd deepep-nvshmem && \
    NVSHMEM_SHMEM_SUPPORT=0 \
    NVSHMEM_UCX_SUPPORT=0 \
    NVSHMEM_USE_NCCL=0 \
    NVSHMEM_MPI_SUPPORT=0 \
    NVSHMEM_IBGDA_SUPPORT=1 \
    NVSHMEM_PMIX_SUPPORT=0 \
    NVSHMEM_TIMEOUT_DEVICE_POLLING=0 \
    NVSHMEM_USE_GDRCOPY=1 \
    cmake -G Ninja -S . -B build/ -DCMAKE_INSTALL_PREFIX=/workspace/deepep-nvshmem/install && cmake --build build/ --target install
ENV NVSHMEM_DIR=/workspace/deepep-nvshmem/install
ENV LD_LIBRARY_PATH=$NVSHMEM_DIR/lib:$LD_LIBRARY_PATH
ENV PATH=$NVSHMEM_DIR/bin:$PATH
## Build deepep
RUN cd DeepEP && \
    python setup.py install
# Install sglang
RUN pip install --upgrade pip setuptools packaging
RUN pip install --no-cache-dir "sglang[all]==0.5.2"
# Fix packages
RUN pip install --no-cache-dir "tensordict==0.6.2" torchdata "transformers[hf_xet]==4.55.4" accelerate datasets peft hf-transfer \
    "numpy<2.0.0" "pyarrow>=19.0.1" pandas \
    ray[default] codetiming hydra-core pylatexenc qwen-vl-utils wandb dill pybind11 liger-kernel mathruler blobfile xgrammar \
    pytest py-spy pre-commit ruff
# pyext not supported in python3.11, so remove it
# Install bytedray-2.46.0
RUN pip uninstall -y ray bytedray && \
    pip install --no-cache-dir "bytedray[default,bytedance]" && \
    pip install --no-cache-dir "byted-huggingface-hub==0.130.5" && \
    pip uninstall -y wandb && \
    pip install --no-cache-dir byted-wandb -i https://bytedpypi.byted.org/simple
RUN pip uninstall -y pynvml nvidia-ml-py && \
    pip install --no-cache-dir --upgrade "nvidia-ml-py>=12.560.30" "fastapi[standard]>=0.115.0" "optree>=0.13.0" "pydantic>=2.9" "grpcio>=1.62.1"
# Install TransformerEngine
RUN export NVTE_FRAMEWORK=pytorch && pip3 install --no-deps --no-cache-dir --no-build-isolation git+https://github.com/NVIDIA/TransformerEngine.git@v2.2.1
# Install Megatron-LM
RUN git clone -b core_v0.13.0 https://github.com/NVIDIA/Megatron-LM.git && \
    cd Megatron-LM && pip3 install --no-deps -e .
# Install mbridge
RUN pip3 install --no-cache-dir git+https://github.com/ISEEKYAN/mbridge.git
# Add tiger user
RUN userdel ubuntu && \
    groupadd --non-unique -g 1000 tiger && \
    useradd -g 1000 -u 1000 -d /home/tiger -m tiger && \
    mkdir -p /home/tiger/.service/ && \
    mkdir -p /home/tiger/.local/share/code-server/User/ && \
    chown -R tiger:tiger /home/tiger && \
    mkdir -p /opt/tiger && \
    chown tiger:tiger /opt/tiger && \
    mkdir -p /opt/log/tiger && \
    chown -R tiger:tiger /opt/log && \
    mkdir -p /var/log/tiger && \
    chown tiger:tiger /var/log/tiger
# Add tiger to sudo
RUN apt-get update && \
    apt-get install -y sudo && \
    apt-get clean
RUN mkdir -p /etc/sudoers.d && \
    echo "tiger ALL=(ALL) NOPASSWD: ALL" >> /etc/sudoers && \
    echo "tiger ALL=(ALL) NOPASSWD: ALL" >> /etc/sudoers.d/sudoers && \
    echo "Cmnd_Alias TIGER_COMMANDS = /usr/bin/svstat, /usr/bin/svc, /etc/init.d/nginx, /usr/bin/uwsgi, /usr/sbin/iotop, /sbin/setcap, /opt/tiger/bin/cgroups_root_util, /usr/sbin/tcpdump, /usr/bin/perf, /bin/echo_oom" >> /etc/sudoers.d/tiger && \
    echo "tiger ALL=(ALL) NOPASSWD: TIGER_COMMANDS" >> /etc/sudoers.d/tiger
# Add tiger permission
RUN groupadd python-users && \
    usermod -aG python-users root && \
    usermod -aG python-users tiger && \
    chown -R root:python-users /usr/local/lib/python3.12/dist-packages/ && \
    chmod -R g+w /usr/local/lib/python3.12/dist-packages/ && \
    chmod g+s /usr/local/lib/python3.12/dist-packages/
RUN su tiger && \
    bash -c "$(curl --silent --location --request POST "${MERLIN_HOST_URL}/api/v3/mlx/job/get-cli-script")"
# unset proxy
RUN unset http_proxy https_proxy no_proxy
ENV http_proxy=
ENV https_proxy=
ENV no_proxy=