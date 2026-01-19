FROM nvidia/cuda:12.2.2-devel-ubuntu22.04
### Docker file for EVO2
ENV DEBIAN_FRONTEND=noninteractive TZ=Etc/UTC
ENV HOME=/workspace/mnt/sod2-project/csb4/wgs/johan/

RUN apt-get update && apt-get install -y --fix-missing \
    python3 \
    python3-pip \
    python3-dev \
    git \
    curl \
    wget \
    aria2 \
    python-is-python3 \
    build-essential \
    && rm -rf /var/lib/apt/lists/* 
    
RUN apt-get update && apt-get install -y software-properties-common \
 && add-apt-repository ppa:deadsnakes/ppa \
 && apt-get update \
 && apt-get install -y \
      python3.12 \
      python3.12-dev \
      python3.12-venv \
      python3.12-gdbm \
      python3.12-tk \
 && curl -sS https://bootstrap.pypa.io/get-pip.py | python3.12 \
 && rm -rf /var/lib/apt/lists/*


RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1 \
 && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 2 \
 && update-alternatives --set python3 /usr/bin/python3.12

RUN curl -sS https://bootstrap.pypa.io/get-pip.py | python3.12

RUN wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb && \
    dpkg -i cuda-keyring_1.1-1_all.deb && \
    apt-get update && \
    apt-get -y install cudnn-cuda-12

RUN pip3 install --upgrade pip \
 && pip3 install \
    torch \
    torchvision \
    torchaudio\
    --extra-index-url https://download.pytorch.org/whl/cu122

# Fix for distutils deprecation
RUN pip install --upgrade pip setuptools setuptools-scm wheel

RUN pip install \
    packaging

RUN pip install --no-input \
    transformers \
    datasets \
    pandas \
    transformer_engine[pytorch] --no-build-isolation \
   
RUN pip install --no-input \
    flash-attn==2.8.0.post2 --no-build-isolation 



# docker build -t evo2:latest .
# docker run -it --rm --gpus '"device=6"' -v $(pwd):/workspace -w /workspace evo2:latest
# docker run -it --rm --gpus '"device=6"' -v .:/workspace -e USER=$(whoami) -e UID=$(id -u) -e GID=$(id -g) --user $(id -u):$(id -g) evo2:latest