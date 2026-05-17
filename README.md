# 计算机视觉课程作业代码

**蔡长霄 · 23307110294**

PyTorch：Oxford-IIIT Pet 分类（ResNet）、VisDrone + YOLOv8 检测与跟踪、Pet trimap 上的手写 U-Net 分割。

## 环境

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130  # 按本机 CUDA 调整
pip install -r requirements.txt
pip install wandb && wandb login   # 可选，用于记录曲线
```

首次运行会从 `torchvision` 下载 Pet 数据到 `./data`。Windows 若 DataLoader 报错可加 `--num-workers 0`。

## Task1 · Pet 分类

```bash
python task1/train.py --quick    # 冒烟

python task1/train.py --epochs 30 --wandb --wandb-project cv_hw2_task1
python task1/train.py --scratch --epochs 60 --wandb --wandb-project cv_hw2_task1
python task1/train.py --use-se --epochs 30 --wandb --wandb-project cv_hw2_task1

# Head LR × backbone_lr_mult 网格（可选）
python task1/run_hyperparam_sweep.py --preset lr_backbone --wandb --parallel --gpus 0,1
```

默认：`--lr 3e-4`，`--backbone-lr-mult 0.05`（主干 LR = lr × mult）。产出目录：`runs/task1/<run>/`（含 `metrics.csv`、`best.pt`、`final_metrics.json`）。

## Task2 · VisDrone → YOLO → 检测 / 跟踪 / 越线计数

1. 将官方 DET 标注转为 YOLO txt（路径改成你的解压目录）：

```bash
python task2/convert_visdrone_to_yolo.py --images .../train/images --annotations .../train/annotations \
  --out-root .../yolo_visdrone --subset train
python task2/convert_visdrone_to_yolo.py --images .../val/images --annotations .../val/annotations \
  --out-root .../yolo_visdrone --subset val
```

2. 复制 `task2/datasets/visdrone.template.yaml` 为 `visdrone.local.yaml`，把其中 `path` 设为数据集根目录绝对路径（该文件勿提交仓库时可只在本地保留）。

3. 训练：

```bash
python task2/train_yolo.py --data task2/datasets/visdrone.local.yaml --model yolov8n.pt --epochs 50 --batch 16
```

4. 跟踪与越线计数（`--line` 为归一化坐标 `x1,y1,x2,y2`）。仓库根目录附带示例素材 `路口1.mp4`、`路口2.mp4`。**课程报告与提交采用的跟踪结果视频**为 `runs/task2/track_outputs/lukou1_tracked.mp4`（体积较大时请与权重一并上传网盘，报告中写明链接）。

```bash
python task2/track_and_count.py --weights runs/task2/visdrone_yolov8/weights/best.pt \
  --source 路口1.mp4 --out runs/task2/track_outputs/lukou1_tracked.mp4 --line 0.08,0.64,0.74,0.64
```

5. 导出连续帧：`python task2/export_frames.py --video ... --start-frame N --num-frames 4 --out-dir ...`

## Task3 · U-Net 分割（CE / Dice / 组合）

```bash
python task3/train.py --loss-mode ce   --wandb --wandb-project cv_hw2_task3 --epochs 60 --batch-size 8 --img-size 160
python task3/train.py --loss-mode dice --wandb --wandb-project cv_hw2_task3 --epochs 60 --batch-size 8 --img-size 160
python task3/train.py --loss-mode both --wandb --wandb-project cv_hw2_task3 --epochs 60 --batch-size 8 --img-size 160
```

产出：`runs/task3/<run>/metrics.csv`、`best.pt`、`final_metrics.json`。

## 权重与数据

训练日志与 checkpoint 体积较大，默认不入库（见 `.gitignore`）。权重请按课程要求上传网盘，在 PDF 报告中填写链接。Task2 **跟踪结果成片**采用 `runs/task2/track_outputs/lukou1_tracked.mp4`，同样建议随权重上传网盘并在报告中注明。
