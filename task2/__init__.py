VISDRONE_YOLO_CLASS_NAMES = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
]

# VisDrone DET 注释里常见为 1-10（与上面顺序对齐）。若数据源使用 0-9，本仓库转换脚本会做兼容。


def yaml_class_lines() -> str:
    lines = ["names:"]
    for i, name in enumerate(VISDRONE_YOLO_CLASS_NAMES):
        lines.append(f"  {i}: {name}")
    return "\n".join(lines)


def num_visdrone_classes() -> int:
    return len(VISDRONE_YOLO_CLASS_NAMES)
