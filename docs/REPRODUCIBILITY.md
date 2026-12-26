# Reproducing the results

The repository holds the code, the measured evidence and the weights of the two CIFAR classifiers. It
does not hold the datasets, the pretrained detectors or the environment. This file says how to obtain
each.

## 1. Checking the evidence

The tables of the thesis are rebuilt from the committed measurements, which needs no GPU, dataset or
checkpoint. The plans are rebuilt from the committed sensitivity tables, which needs the four
checkpoints, because the parameters a plan removes are counted on the network:

```bash
pip install -e ".[thesis]"      # Python 3.10
cd thesis
python scripts/verify_derived_tables.py              # every derived table regenerates identically
python scripts/verify_reproduction.py --all-plans    # every plan is allocated again and compared
```

`verify_derived_tables.py --with-reachable-mass` also rebuilds the operation counts and the
reachable parameters, which loads the four checkpoints. The comparison is exact, so a newer Python with a
newer numpy can report two tables as different when only the last digit has changed.

## 2. Environment

The package itself needs only `torch` and `numpy`: `pip install -e .`

The YOLO-NAS-Pose-N results need `super_gradients`, which supports Python 3.10 and an old numpy. The
versions used for the thesis:

| package | version | package | version |
|---|---|---|---|
| Python | 3.10.12 | scipy | 1.13.1 |
| torch | 2.11.0+cu130 | pandas | 2.3.3 |
| torchvision | 0.26.0+cu130 | matplotlib | 3.10.9 |
| super\_gradients | 3.7.1 | scikit-learn | 1.7.2 |
| numpy | 1.23.0 | pycocotools | 2.0.11 |
| torchmetrics | 0.8.0 | | |

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
pip install super_gradients==3.7.1 numpy==1.23.0 scipy==1.13.1 pandas==2.3.3 matplotlib==3.10.9 \
            torchmetrics==0.8.0 scikit-learn==1.7.2 pycocotools==2.0.11 pytest
pip install -e . --no-deps
```

Install `super_gradients` before anything that could upgrade numpy.

**RF-DETR** pins dependencies that conflict with `super_gradients`, so it is installed in a folder of
its own, which `networks/vendored.py` adds to the import path:

```bash
pip install --no-deps --target outputs/detector_pkgs rfdetr==1.9.1 ultralytics==8.4.117 \
    pydantic==2.13.4 pydantic_core==2.46.4 annotated_types==0.8.0 typing_inspection==0.4.4 \
    transformers==5.14.1 timm==1.0.28 tokenizers==0.22.2 huggingface_hub==1.26.0 hf_xet==1.6.0 \
    safetensors==0.8.0 httpx==0.28.1 httpcore==1.0.9 h11==0.16.0 anyio==4.14.2 sniffio==1.3.1 \
    idna==3.18 certifi==2026.7.22 polars==1.43.2 regex==2026.7.19 py_cpuinfo==9.0.0 \
    ultralytics_thop==2.1.6
```

Operation counts come from torch's own counter, whose formulas can change between releases. The
versions under which the counts reproduce are listed in `torch_versions_verified`, in
`thesis/results_final/cross_model/derived_tables/mac_costs.json`.

## 3. Checkpoints

| network | file | md5 | where from |
|---|---|---|---|
| YOLO-NAS-Pose-N | `yolo_nas_pose_n_coco_pose.pth` | `dc3e09f0629ac3689ddad28197279320` | SuperGradients' published weights |
| RF-DETR-Large | `rf-detr-large-2026.pth` | `5cb72153541cbcb9aa6efa26222acc75` | [published by the `rfdetr` package](https://storage.googleapis.com/rfdetr/rf-detr-large-2026.pth) |
| SimpleCNN | `simple_cnn_cifar10.pt` | `1a96d797b1085ac7931927ae33e02417` | trained for the thesis |
| ResNet-20 | `resnet20_cifar10_seed0.pt` | `92b5b3e53e4dba59b8aed086f893dd42` | trained for the thesis |

The two CIFAR files are in the repository, in `networks/simplecnn/checkpoints/` and
`networks/resnet20/checkpoints/`. The two detector files are not, since they are other people's work:
download them to `~/.cache/torch/hub/checkpoints/`.

Two public checkpoints are called RF-DETR-Large. The one used here is `rf-detr-large-2026.pth`, with a
ViT-S encoder and a 256-wide decoder. `rf-detr-large.pth` is a different, older network.
`scripts/admission.py` refuses a file whose md5 differs from the one above.

## 4. Datasets

`thesis/scripts/download_coco_pose.sh --train` fetches COCO 2017 into `~/data/coco`: both annotation
sets, the 5,000 `val2017` images on which the detectors are scored, and the `train2017` images from
which the calibration and planning sets are drawn. Without `--train` only evaluation is possible.

CIFAR-10 goes in `data/`:

```bash
python -c "import torchvision; torchvision.datasets.CIFAR10('data', download=True)"
```

`networks/splits.py` defines which images each step may read, and checks that the sets are disjoint.

## 5. Repeating the measurements

`thesis/scripts/remeasure.sh`, run from `thesis/`, repeats every step of [PIPELINE.md](PIPELINE.md) for
one network with the settings of [PROTOCOL.md](PROTOCOL.md). The classifiers run on a CPU; the
detectors need a GPU. Run one measurement at a time on a machine.

From `thesis/`, `python scripts/compare_cells.py <committed> <new>` then compares two result directories, every column
but the times. On the same machine and versions the CIFAR results repeat exactly.

Wall-clock times are not comparable across machines.
