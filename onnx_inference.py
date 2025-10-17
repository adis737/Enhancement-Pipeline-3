"""
ONNX-only inference module for UDNet model.
This module provides inference capabilities without PyTorch dependency.
"""

import numpy as np
from PIL import Image
from typing import Optional, Tuple


def to_multiple_of_8(w: int, h: int) -> Tuple[int, int]:
    """Resize dimensions to be multiples of 8."""
    return w - (w % 8), h - (h % 8)


def preprocess_image(pil_img: Image.Image) -> np.ndarray:
    """Preprocess PIL image for ONNX inference."""
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(chw, 0).astype(np.float32)


def postprocess_output(out: np.ndarray) -> Image.Image:
    """Postprocess ONNX output to PIL image."""
    out = np.clip(out[0].transpose(1, 2, 0), 0.0, 1.0)
    return Image.fromarray((out * 255.0).round().astype(np.uint8))


def apply_gray_world_balance(pil_img: Image.Image) -> Image.Image:
    """Apply gray-world white balance to neutralize color cast."""
    arr = np.asarray(pil_img).astype(np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        return pil_img
    mean = arr.reshape(-1, 3).mean(axis=0) + 1e-6
    gray = float(mean.mean())
    scale = gray / mean
    balanced = (arr * scale).clip(0, 255).astype(np.uint8)
    return Image.fromarray(balanced)


def enhance_image_onnx(
    pil_img: Image.Image,
    onnx_session,
    input_name: str,
    output_name: str,
    neutralize_cast: bool = False,
    saturation: float = 1.0,
    max_side: Optional[int] = None
) -> Image.Image:
    """
    Enhance image using ONNX model.
    
    Args:
        pil_img: Input PIL image
        onnx_session: ONNX Runtime inference session
        input_name: Input tensor name
        output_name: Output tensor name
        neutralize_cast: Whether to apply gray-world balance
        saturation: Saturation enhancement factor
        max_side: Maximum side length for memory optimization
    
    Returns:
        Enhanced PIL image
    """
    original_size = pil_img.size
    
    # Optional downscale for memory safety
    if max_side is not None and max_side > 0:
        w, h = pil_img.size
        scale = min(1.0, float(max_side) / float(max(w, h)))
        if scale < 1.0:
            new_w = max(8, int(round(w * scale)))
            new_h = max(8, int(round(h * scale)))
            pil_img = pil_img.resize((new_w, new_h), Image.BICUBIC)
    
    # Resize to multiple of 8
    w, h = pil_img.size
    new_w, new_h = to_multiple_of_8(w, h)
    pil_resized = pil_img.resize((new_w, new_h), Image.BICUBIC)
    
    # Preprocess and run inference
    inp = preprocess_image(pil_resized)
    out = onnx_session.run([output_name], {input_name: inp})[0]
    out_pil = postprocess_output(out)
    
    # Resize back to original size
    out_pil = out_pil.resize(original_size, Image.BICUBIC)
    
    # Apply post-processing
    if neutralize_cast:
        out_pil = apply_gray_world_balance(out_pil)
    
    if abs(saturation - 1.0) > 1e-3:
        try:
            from PIL import ImageEnhance
            out_pil = ImageEnhance.Color(out_pil).enhance(max(0.0, saturation))
        except Exception:
            pass
    
    return out_pil


def create_onnx_session(onnx_path: str):
    """Create ONNX Runtime session with CPU provider."""
    try:
        import onnxruntime as ort
        providers = ["CPUExecutionProvider"]
        session = ort.InferenceSession(onnx_path, providers=providers)
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
        return session, input_name, output_name
    except Exception as e:
        raise RuntimeError(f"Failed to create ONNX session: {e}")
