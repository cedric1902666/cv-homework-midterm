# 计算机视觉课程作业代码

**蔡长霄 · 23307110294**

Oxford-IIIT Pet · ResNet 分类；VisDrone · YOLOv8 检测与跟踪；Pet trimap · 手写 U-Net 分割。

## 环境

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
pip install wandb && wandb login
```

Windows 激活虚拟环境：`.venv\Scripts\activate`。PyTorch 安装 URL 按本机 CUDA 在 [pytorch.org](https://pytorch.org) 选择对应索引。`wandb` 可省略。

首次运行会通过 `torchvision` 拉取 Pet 数据至 `./data`。Windows 下 DataLoader 异常时可加 `--num-workers 0`。

## Task1 · Pet 分类

```bash
python task1/train.py --quick

python task1/train.py --epochs 30 --wandb --wandb-project cv_hw2_task1
python task1/train.py --scratch --epochs 60 --wandb --wandb-project cv_hw2_task1
python task1/train.py --use-se --epochs 30 --wandb --wandb-project cv_hw2_task1

python task1/run_hyperparam_sweep.py --preset lr_backbone --wandb --parallel --gpus 0,1
```

默认 `--lr 3e-4`，`--backbone-lr-mult 0.05`，主干学习率为二者乘积。输出目录 `runs/task1/<run>/`，含 `metrics.csv`、`best.pt`、`final_metrics.json`。

## Task2 · VisDrone / YOLO / 跟踪 / 越线计数

转换标注：

```bash
python task2/convert_visdrone_to_yolo.py --images .../train/images --annotations .../train/annotations \
  --out-root .../yolo_visdrone --subset train
python task2/convert_visdrone_to_yolo.py --images .../val/images --annotations .../val/annotations \
  --out-root .../yolo_visdrone --subset val
```

复制 `task2/datasets/visdrone.template.yaml` 为 `task2/datasets/visdrone.local.yaml`，将其中 `path` 设为数据集根目录绝对路径。

训练：

```bash
python task2/train_yolo.py --data task2/datasets/visdrone.local.yaml --model yolov8n.pt --epochs 50 --batch 16
```

跟踪与越线：`--line` 为归一化坐标 `x1,y1,x2,y2`。根目录示例视频 `路口1.mp4`、`路口2.mp4`。报告中的跟踪成片路径：`runs/task2/track_outputs/lukou1_tracked.mp4`。

```bash
python task2/track_and_count.py --weights runs/task2/visdrone_yolov8/weights/best.pt \
  --source 路口1.mp4 --out runs/task2/track_outputs/lukou1_tracked.mp4 --line 0.08,0.64,0.74,0.64
```

导出连续帧：

```bash
python task2/export_frames.py --video ... --start-frame N --num-frames 4 --out-dir ...
```

## Task3 · U-Net 分割

```bash
python task3/train.py --loss-mode ce   --wandb --wandb-project cv_hw2_task3 --epochs 60 --batch-size 8 --img-size 160
python task3/train.py --loss-mode dice --wandb --wandb-project cv_hw2_task3 --epochs 60 --batch-size 8 --img-size 160
python task3/train.py --loss-mode both --wandb --wandb-project cv_hw2_task3 --epochs 60 --batch-size 8 --img-size 160
```

输出目录 `runs/task3/<run>/`，含 `metrics.csv`、`best.pt`、`final_metrics.json`。

## 产出物说明

`runs/`、`data/`、`wandb/` 与权重文件默认不入版本库，规则见 `.gitignore`。Checkpoint 与 Task2 成片 `runs/task2/track_outputs/lukou1_tracked.mp4` 按课程要求另行托管并在报告中给出链接。
