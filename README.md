### AdaAug
AdaAug: Learning class- and instance-adaptive augmentation policies.

### Table of Contents

1. [Introduction](#introduction)
2. [Getting Started](#getting-started)
3. [Run Search](#run-adaaug-search)
4. [Run Training](#run-adaaug-training)
5. [Citation](#citation)
6. [References & Opensources](#references-&-opensources)

### Introduction

AdaAug is a framework that finds class- and instance-adaptive data augmentation policies to augment a given dataset.

This repository contains code for the work "AdaAug: Learning class- and instance-adaptive data augmentation policies" (https://openreview.net/forum?id=rWXfFogxRJN) implemented using the PyTorch library.

### Getting Started
Code supports Python 3.

####  Install requirements

```shell
pip install -r requirements.txt
```

### Run AdaAug search
Script to search for the augmentation policy is located in `scripts/search.sh`. Configure the run through environment variables in `.search.env`.

For a local shell run:

```shell
cp .search.env.example .search.env
set -a
. ./.search.env
set +a
bash scripts/search.sh
```

The training log and candidate policies of the search will be output to the `./search` directory.

#### Run search in Docker or Kubernetes

Copy `.search.env.example` to `.search.env` and edit the variables to configure the search. `.search.env` is git-ignored; the same values are used for either runtime.

Build and run the Docker image from the repository root:

```powershell
Copy-Item .search.env.example .search.env
docker build -t adaptive-augment-search:latest .
docker run --rm --env-file .search.env `
  --mount "type=bind,source=$($PWD.Path)\search,target=/app/search" `
  adaptive-augment-search:latest > search.log 2>&1
```

The image includes `data/`, so it does not need a data bind mount. The redirection writes both standard output and errors to `search.log`; use `> search.log` alone to redirect only standard output.

For Kubernetes, make the environment file available as a ConfigMap and apply the Pod/PVC manifest:

```shell
kubectl create configmap ada-aug-search-config --from-env-file=.search.env --dry-run=client -o yaml | kubectl apply -f -
kubectl apply -f k8s/search-pod.yaml
kubectl logs -f pod/ada-aug-search
```

The manifest creates a 10 GiB persistent volume claim for search results. The cluster needs a default StorageClass, and the image must be available to the cluster (push it to a registry or load it into the cluster). After changing `.search.env`, reapply the ConfigMap and recreate the Pod to use the updated settings.

### Run AdaAug training
Configure training through environment variables in `.train.env`. Copy `.train.env.example` to `.train.env`, then set `GF_MODEL_PATH` and `H_MODEL_PATH` to the searched model directories. The results will be output to the `./eval` directory.

```shell
cp .train.env.example .train.env
set -a
. ./.train.env
set +a
bash scripts/train.sh
```

For Kubernetes, create a ConfigMap from the same environment file and apply the indexed Job:

```shell
kubectl create configmap ada-aug-train-config --from-env-file=.train.env --dry-run=client -o yaml | kubectl apply -f -
kubectl apply -f k8s/train-job.yaml
```

### Citation
If you use this code in your research, please cite our paper.
```
@inproceedings{cheung2022adaaug,
  title     =  {AdaAug: Learning class and instance-adaptive data augmentation policies},
  author    =  {Tsz-Him Cheung and Dit-Yan Yeung},
  booktitle =  {International Conference on Learning Representations},
  year      =  {2022},
  url       =  {https://openreview.net/forum?id=rWXfFogxRJN}
}
```

### References & Opensources
Part of our implementation is adopted from the Fast AutoAugment and DADA repositories.
- Fast AutoAugment (https://github.com/kakaobrain/fast-autoaugment)
- DADA (https://github.com/VDIGPKU/DADA)
