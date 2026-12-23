"""多引擎统一 OCR 识别适配层（RapidOCR 通用主引擎 + V1–V5 本地自研模型 + TrOCR）。"""

import importlib.util
import os
import time
from typing import Any
import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from core.schemas import OCRBox, OCRResult
from utils.image_processing import (
    extract_character_patches,
    process_image,
    unified_enhance_image,
)

# 引擎元数据注册表（按推荐顺序排列）
ENGINE_SPECS: list[dict[str, Any]] = [
    {
        "id": "rapidocr",
        "label": "RapidOCR (PP-OCRv4 通用中英文)",
        "category": "general",
        "description": "工业级轻量化 ONNX 引擎，支持中英文、多行排版、自然场景检测与识别（默认主引擎）",
        "weight_path": None,
        "supports_chinese": True,
    },
    {
        "id": "v1_cnn",
        "label": "V1 传统投影切分 + CNN (纯数字)",
        "category": "lab",
        "description": "传统垂直投影切分 + SimpleDigitCNN 单字符分类（仅限纯数字 0-9）",
        "weight_path": "models/best_model.pth",
        "supports_chinese": False,
    },
    {
        "id": "v2_crnn",
        "label": "V2 CRNN + CTC (数字序列)",
        "category": "lab",
        "description": "CNN + Bi-LSTM + CTC 端到端定高序列建模（仅限数字序列）",
        "weight_path": "models/best_crnn.pth",
        "supports_chinese": False,
    },
    {
        "id": "v3_seq2seq",
        "label": "V3 Seq2Seq + Attention (日期/编号)",
        "category": "lab",
        "description": "CNN 编码 + Bahdanau Attention 解码（支持 0-9 与 -, :, A, B, C）",
        "weight_path": "models/best_v3_seq2seq.pth",
        "supports_chinese": False,
    },
    {
        "id": "v4_joint",
        "label": "V4 CNN + Transformer 双轨联合",
        "category": "lab",
        "description": "Transformer Encoder + CTC/Attention 双分支联合解码（0-9, -, :, A-C）",
        "weight_path": "models/best_v4_joint.pth",
        "supports_chinese": False,
    },
    {
        "id": "v4_stn",
        "label": "V4 + STN 空间矫正联合",
        "category": "lab",
        "description": "前置 Spatial Transformer Network 几何矫正 + V4 双轨联合架构",
        "weight_path": "models/best_v4_stn_joint.pth",
        "supports_chinese": False,
    },
    {
        "id": "v5_vit",
        "label": "V5 微型 ViT-OCR (纯 Transformer)",
        "category": "lab",
        "description": "无 CNN 纯 Patch Embedding + ViT Encoder/Decoder（0-9, -, :, A-C）",
        "weight_path": "models/best_v5_vit.pth",
        "supports_chinese": False,
    },
    {
        "id": "trocr_printed",
        "label": "V5 预训练 TrOCR (英文印刷体)",
        "category": "general",
        "description": "HuggingFace microsoft/trocr-small-printed（需联网或本地已有缓存，擅长英文单行）",
        "weight_path": None,
        "supports_chinese": False,
    },
]

_ENGINE_CACHE: dict[str, Any] = {}
_GRAY_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Lambda(lambda x: 1.0 - x),
    transforms.Normalize((0.5,), (0.5,)),
])


def clear_engine_cache() -> None:
    """清空已缓存的模型实例（重新训练权重后调用）。"""
    _ENGINE_CACHE.clear()


def get_engine_spec(engine_id: str) -> dict[str, Any]:
    """按引擎 ID 获取元信息。"""
    for spec in ENGINE_SPECS:
        if spec["id"] == engine_id:
            return spec
    raise ValueError(f"未知的 OCR 引擎 ID: {engine_id}")


def get_available_engines() -> list[dict[str, Any]]:
    """返回所有引擎状态列表，标记权重或依赖是否就绪。"""
    has_rapidocr = importlib.util.find_spec("rapidocr_onnxruntime") is not None
    has_transformers = importlib.util.find_spec("transformers") is not None

    items = []
    for spec in ENGINE_SPECS:
        entry = dict(spec)
        if spec["id"] == "rapidocr":
            entry["available"] = has_rapidocr
            entry["status_note"] = "就绪" if has_rapidocr else "未安装 rapidocr-onnxruntime"
        elif spec["id"] == "trocr_printed":
            entry["available"] = has_transformers
            entry["status_note"] = "按需在线加载" if has_transformers else "未安装 transformers"
        else:
            w_path = spec["weight_path"]
            exists = bool(w_path and os.path.exists(w_path))
            entry["available"] = exists
            entry["status_note"] = "权重就绪" if exists else f"缺少权重 {w_path}"
        items.append(entry)
    return items


def _get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _rect_to_poly(x1: float, y1: float, x2: float, y2: float) -> list[list[float]]:
    return [[float(x1), float(y1)], [float(x2), float(y1)], [float(x2), float(y2)], [float(x1), float(y2)]]


def _extract_lines_with_boxes(image_gray: Image.Image) -> list[tuple[Image.Image, list[list[float]]]]:
    """基于连通域与水平投影切分多行文本，同时返回每行在原图中的四点坐标框。"""
    img_np = np.array(image_gray.convert("L"))
    h, w = img_np.shape
    _, binary_inv = cv2.threshold(img_np, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return [(image_gray, _rect_to_poly(0, 0, w, h))]

    min_area = (h * w) * 0.0005
    valid = [c for c in contours if cv2.contourArea(c) > min_area] or [
        c for c in contours if cv2.contourArea(c) > 5
    ]
    if not valid:
        return [(image_gray, _rect_to_poly(0, 0, w, h))]

    mask = np.zeros_like(binary_inv)
    cv2.drawContours(mask, valid, -1, 255, thickness=cv2.FILLED)
    horiz_proj = np.sum(mask, axis=1)
    row_threshold = 255 * 3

    row_ranges: list[tuple[int, int]] = []
    in_line = False
    start_y = 0
    for y, val in enumerate(horiz_proj):
        if not in_line and val > row_threshold:
            in_line = True
            start_y = y
        elif in_line and val <= row_threshold:
            in_line = False
            if y - start_y > 8:
                row_ranges.append((start_y, y))
    if in_line and (h - start_y > 8):
        row_ranges.append((start_y, h))

    if not row_ranges:
        bx, by, bw, bh = cv2.boundingRect(np.vstack(valid))
        row_ranges.append((by, by + bh))

    results: list[tuple[Image.Image, list[list[float]]]] = []
    margin = 5
    for y_s, y_e in row_ranges:
        coords = cv2.findNonZero(mask[y_s:y_e, :])
        if coords is None:
            continue
        rx, _, rw, _ = cv2.boundingRect(coords)
        x1, y1 = max(0, rx - margin), max(0, y_s - margin)
        x2, y2 = min(w, rx + rw + margin), min(h, y_e + margin)
        crop = image_gray.crop((x1, y1, x2, y2))
        results.append((crop, _rect_to_poly(x1, y1, x2, y2)))

    return results or [(image_gray, _rect_to_poly(0, 0, w, h))]


def _pack_line_to_canvas(line_pil: Image.Image, target_w: int = 256, target_h: int = 32) -> Image.Image:
    """将单行灰度图等比缩放至 32px 高并贴入 256x32 白底画布。"""
    orig_w, orig_h = line_pil.size
    new_w = max(1, min(target_w, int(orig_w * (target_h / max(orig_h, 1)))))
    scaled = line_pil.resize((new_w, target_h), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (target_w, target_h), color=255)
    canvas.paste(scaled, (min(5, target_w - new_w), 0))
    return canvas


def _load_rapidocr():
    if "rapidocr" not in _ENGINE_CACHE:
        from rapidocr_onnxruntime import RapidOCR

        _ENGINE_CACHE["rapidocr"] = RapidOCR()
    return _ENGINE_CACHE["rapidocr"]


def _infer_rapidocr(image_pil: Image.Image) -> tuple[list[OCRBox], str]:
    engine = _load_rapidocr()
    img_bgr = cv2.cvtColor(np.array(image_pil.convert("RGB")), cv2.COLOR_RGB2BGR)
    raw_result, _ = engine(img_bgr)
    if not raw_result:
        return [], ""

    boxes = [
        OCRBox(
            box=[[float(pt[0]), float(pt[1])] for pt in item[0]],
            text=str(item[1]),
            confidence=float(item[2]),
        )
        for item in raw_result
    ]
    full_text = "\n".join(b.text for b in boxes)
    return boxes, full_text


def _infer_v1_cnn(image_pil: Image.Image) -> tuple[list[OCRBox], str]:
    from models.cnn_classifier import SimpleDigitCNN

    device = _get_device()
    if "v1_cnn" not in _ENGINE_CACHE:
        model_path = "models/best_model.pth"
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"缺少 V1 权重文件：{model_path}")
        model = SimpleDigitCNN()
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        model.to(device).eval()
        _ENGINE_CACHE["v1_cnn"] = model

    model = _ENGINE_CACHE["v1_cnn"]
    enhanced = unified_enhance_image(image_pil, apply_skew_correction=False)["image"]
    gray_img, _, _, bboxes, _ = process_image(enhanced)
    patches = extract_character_patches(gray_img, bboxes)
    if not patches:
        return [], ""

    boxes: list[OCRBox] = []
    with torch.no_grad():
        for bbox, patch in zip(bboxes, patches):
            tensor_in = _GRAY_TRANSFORM(patch).unsqueeze(0).to(device)
            probs = torch.softmax(model(tensor_in), dim=1)
            conf, pred_cls = torch.max(probs, dim=1)
            x1, y1, x2, y2 = bbox
            boxes.append(OCRBox(box=_rect_to_poly(x1, y1, x2, y2), text=str(pred_cls.item()), confidence=float(conf.item())))

    return boxes, "".join(b.text for b in boxes)


def _infer_v2_crnn(image_pil: Image.Image) -> tuple[list[OCRBox], str]:
    from models.crnn_ctc import CRNN

    device = _get_device()
    if "v2_crnn" not in _ENGINE_CACHE:
        model_path = "models/best_crnn.pth"
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"缺少 V2 权重文件：{model_path}")
        model = CRNN(num_classes=11)
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        model.to(device).eval()
        _ENGINE_CACHE["v2_crnn"] = model

    model = _ENGINE_CACHE["v2_crnn"]
    enhanced = unified_enhance_image(image_pil)["image"]
    lines = _extract_lines_with_boxes(enhanced)

    boxes: list[OCRBox] = []
    with torch.no_grad():
        for line_img, poly in lines:
            canv = _pack_line_to_canvas(line_img)
            tensor_in = _GRAY_TRANSFORM(canv).unsqueeze(0).to(device)
            probs = torch.softmax(model(tensor_in), dim=2).squeeze(1).cpu().numpy()  # [T, 11]
            best_ids = np.argmax(probs, axis=1)
            best_scores = np.max(probs, axis=1)

            chars: list[str] = []
            scores: list[float] = []
            prev_id = -1
            for idx, sc in zip(best_ids, best_scores):
                if idx != prev_id and idx != 0:
                    chars.append(str(int(idx) - 1))
                    scores.append(float(sc))
                prev_id = int(idx)
            text = "".join(chars)
            conf = float(np.mean(scores)) if scores else 0.0
            if text:
                boxes.append(OCRBox(box=poly, text=text, confidence=conf))

    return boxes, "\n".join(b.text for b in boxes)


def _infer_v3_seq2seq(image_pil: Image.Image) -> tuple[list[OCRBox], str]:
    from models.seq2seq_attn import Seq2Seq
    from train_v3 import EOS_TOKEN, VOCAB_SIZE, id2char

    device = _get_device()
    if "v3_seq2seq" not in _ENGINE_CACHE:
        model_path = "models/best_v3_seq2seq.pth"
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"缺少 V3 权重文件：{model_path}")
        model = Seq2Seq(vocab_size=VOCAB_SIZE)
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        model.to(device).eval()
        _ENGINE_CACHE["v3_seq2seq"] = model

    model = _ENGINE_CACHE["v3_seq2seq"]
    enhanced = unified_enhance_image(image_pil)["image"]
    lines = _extract_lines_with_boxes(enhanced)

    boxes: list[OCRBox] = []
    with torch.no_grad():
        for line_img, poly in lines:
            canv = _pack_line_to_canvas(line_img)
            tensor_in = _GRAY_TRANSFORM(canv).unsqueeze(0).to(device)
            outputs, _, _ = model(tensor_in, targets=None, teacher_forcing_ratio=0.0, max_len=15)
            probs = torch.softmax(outputs.squeeze(0), dim=1).cpu().numpy()
            pred_ids = np.argmax(probs, axis=1)

            chars: list[str] = []
            scores: list[float] = []
            for step, pid in enumerate(pred_ids):
                if int(pid) == EOS_TOKEN:
                    break
                chars.append(id2char.get(int(pid), "?"))
                scores.append(float(probs[step, int(pid)]))
            text = "".join(chars)
            conf = float(np.mean(scores)) if scores else 0.0
            if text:
                boxes.append(OCRBox(box=poly, text=text, confidence=conf))

    return boxes, "\n".join(b.text for b in boxes)


def _load_v4_model(cache_key: str, model_path: str, use_stn: bool):
    """自动匹配已保存权重对应的 Transformer 层数与注意力头数，避免形状失配。"""
    from models.v4_transformer_joint import V4JointModel
    from train_v4_joint import VOCAB_SIZE_ATTN, VOCAB_SIZE_CTC

    device = _get_device()
    if cache_key in _ENGINE_CACHE:
        return _ENGINE_CACHE[cache_key]
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"缺少权重文件：{model_path}")

    state = torch.load(model_path, map_location=device, weights_only=True)
    # 根据权重键名反推 Transformer Encoder 层数
    layer_indices = {
        int(k.split(".")[2])
        for k in state.keys()
        if k.startswith("transformer_encoder.layers.")
    }
    num_layers = max(layer_indices) + 1 if layer_indices else 1

    last_err = None
    for nhead in (2, 4, 1):
        try:
            model = V4JointModel(
                output_dim_attn=VOCAB_SIZE_ATTN,
                output_dim_ctc=VOCAB_SIZE_CTC,
                nhead=nhead,
                num_layers=num_layers,
                use_stn=use_stn,
            )
            model.load_state_dict(state)
            model.to(device).eval()
            _ENGINE_CACHE[cache_key] = model
            return model
        except RuntimeError as exc:
            last_err = exc
    raise RuntimeError(f"无法加载 V4 权重 {model_path}: {last_err}")


def _infer_v4(image_pil: Image.Image, use_stn: bool = False) -> tuple[list[OCRBox], str]:
    from train_v4_joint import EOS_TOKEN, id2char_attn

    device = _get_device()
    cache_key = "v4_stn" if use_stn else "v4_joint"
    model_path = "models/best_v4_stn_joint.pth" if use_stn else "models/best_v4_joint.pth"
    model = _load_v4_model(cache_key, model_path, use_stn=use_stn)

    enhanced = unified_enhance_image(image_pil)["image"]
    lines = _extract_lines_with_boxes(enhanced)

    boxes: list[OCRBox] = []
    with torch.no_grad():
        for line_img, poly in lines:
            canv = _pack_line_to_canvas(line_img)
            tensor_in = _GRAY_TRANSFORM(canv).unsqueeze(0).to(device)
            _, outputs_attn, _, _ = model(tensor_in, trg=None, teacher_forcing_ratio=0.0)
            probs = torch.softmax(outputs_attn.squeeze(0), dim=1).cpu().numpy()
            pred_ids = np.argmax(probs, axis=1)

            chars: list[str] = []
            scores: list[float] = []
            for step, pid in enumerate(pred_ids):
                if int(pid) == EOS_TOKEN:
                    break
                chars.append(id2char_attn.get(int(pid), "?"))
                scores.append(float(probs[step, int(pid)]))
            text = "".join(chars)
            conf = float(np.mean(scores)) if scores else 0.0
            if text:
                boxes.append(OCRBox(box=poly, text=text, confidence=conf))

    return boxes, "\n".join(b.text for b in boxes)


def _load_v5_vit():
    from models.v5_vit_ocr import V5ViTOCR
    from train_v5_vit import VOCAB_SIZE

    device = _get_device()
    if "v5_vit" in _ENGINE_CACHE:
        return _ENGINE_CACHE["v5_vit"]

    model_path = "models/best_v5_vit.pth"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"缺少 V5 权重文件：{model_path}")

    state = torch.load(model_path, map_location=device, weights_only=True)
    enc_indices = {int(k.split(".")[1]) for k in state.keys() if k.startswith("encoder_layers.")}
    dec_indices = {int(k.split(".")[1]) for k in state.keys() if k.startswith("decoder_layers.")}
    num_enc = max(enc_indices) + 1 if enc_indices else 2
    num_dec = max(dec_indices) + 1 if dec_indices else 2

    last_err = None
    for nhead in (2, 4, 1):
        try:
            model = V5ViTOCR(
                vocab_size=VOCAB_SIZE,
                d_model=64,
                nhead=nhead,
                num_enc_layers=num_enc,
                num_dec_layers=num_dec,
                dim_ff=256,
            )
            model.load_state_dict(state)
            model.to(device).eval()
            _ENGINE_CACHE["v5_vit"] = model
            return model
        except RuntimeError as exc:
            last_err = exc
    raise RuntimeError(f"无法加载 V5 权重 {model_path}: {last_err}")


def _infer_v5_vit(image_pil: Image.Image) -> tuple[list[OCRBox], str]:
    from train_v5_vit import EOS_TOKEN, PAD_TOKEN, SOS_TOKEN, id2char

    device = _get_device()
    model = _load_v5_vit()
    enhanced = unified_enhance_image(image_pil)["image"]
    lines = _extract_lines_with_boxes(enhanced)

    boxes: list[OCRBox] = []
    with torch.no_grad():
        for line_img, poly in lines:
            canv = _pack_line_to_canvas(line_img)
            tensor_in = _GRAY_TRANSFORM(canv).unsqueeze(0).to(device)
            preds, _, _ = model.inference(tensor_in, SOS_TOKEN, EOS_TOKEN)
            clean_ids = [int(p) for p in preds if int(p) not in (SOS_TOKEN, EOS_TOKEN, PAD_TOKEN)]
            text = "".join(id2char.get(p, "?") for p in clean_ids)
            if text:
                boxes.append(OCRBox(box=poly, text=text, confidence=0.85))

    return boxes, "\n".join(b.text for b in boxes)


def _infer_trocr(image_pil: Image.Image, repo_id: str = "microsoft/trocr-small-printed") -> tuple[list[OCRBox], str]:
    cache_key = f"trocr::{repo_id}"
    if cache_key not in _ENGINE_CACHE:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        processor = TrOCRProcessor.from_pretrained(repo_id)
        model = VisionEncoderDecoderModel.from_pretrained(repo_id)
        device = _get_device()
        model.to(device).eval()
        _ENGINE_CACHE[cache_key] = (processor, model, device)

    processor, model, device = _ENGINE_CACHE[cache_key]
    rgb = image_pil.convert("RGB")
    w, h = rgb.size
    pixel_values = processor(images=rgb, return_tensors="pt").pixel_values.to(device)
    with torch.no_grad():
        out = model.generate(pixel_values, output_scores=True, return_dict_in_generate=True)
    text = processor.batch_decode(out.sequences, skip_special_tokens=True)[0].strip()

    conf = 0.0
    if out.scores:
        step_confs = [float(torch.softmax(score[0], dim=-1).max().item()) for score in out.scores]
        conf = float(np.mean(step_confs)) if step_confs else 0.0

    boxes = [OCRBox(box=_rect_to_poly(0, 0, w, h), text=text, confidence=conf)] if text else []
    return boxes, text


def run_ocr(
    image_pil: Image.Image,
    engine_id: str = "rapidocr",
    source_name: str = "image.png",
    source_type: str = "image",
    page_num: int = 1,
) -> OCRResult:
    """统一 OCR 推理入口，捕获异常并记录毫秒级耗时与平均置信度。"""
    spec = get_engine_spec(engine_id)
    rgb_img = image_pil.convert("RGB")
    width, height = rgb_img.size
    t0 = time.perf_counter()

    try:
        if engine_id == "rapidocr":
            boxes, full_text = _infer_rapidocr(rgb_img)
        elif engine_id == "v1_cnn":
            boxes, full_text = _infer_v1_cnn(rgb_img)
        elif engine_id == "v2_crnn":
            boxes, full_text = _infer_v2_crnn(rgb_img)
        elif engine_id == "v3_seq2seq":
            boxes, full_text = _infer_v3_seq2seq(rgb_img)
        elif engine_id == "v4_joint":
            boxes, full_text = _infer_v4(rgb_img, use_stn=False)
        elif engine_id == "v4_stn":
            boxes, full_text = _infer_v4(rgb_img, use_stn=True)
        elif engine_id == "v5_vit":
            boxes, full_text = _infer_v5_vit(rgb_img)
        elif engine_id == "trocr_printed":
            boxes, full_text = _infer_trocr(rgb_img)
        else:
            raise ValueError(f"不支持的引擎：{engine_id}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        avg_conf = sum(b.confidence for b in boxes) / len(boxes) if boxes else 0.0
        return OCRResult(
            engine=spec["label"],
            source_name=source_name,
            source_type=source_type,
            page_num=page_num,
            boxes=boxes,
            full_text=full_text,
            avg_confidence=avg_conf,
            elapsed_ms=elapsed_ms,
            image_width=width,
            image_height=height,
        )
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return OCRResult(
            engine=spec["label"],
            source_name=source_name,
            source_type=source_type,
            page_num=page_num,
            boxes=[],
            full_text="",
            avg_confidence=0.0,
            elapsed_ms=elapsed_ms,
            image_width=width,
            image_height=height,
            error=str(exc),
        )


def run_benchmark(
    image_pil: Image.Image,
    engine_ids: list[str],
    source_name: str = "benchmark.png",
) -> list[OCRResult]:
    """同图多引擎顺序评测（避免共享显存与 CPU 线程争用导致耗时失真）。"""
    return [run_ocr(image_pil, engine_id=eid, source_name=source_name) for eid in engine_ids]
