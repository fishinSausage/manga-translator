# Modified from meangrinch/MangaTranslator v1.20.2 (Apache-2.0).
import math
import shutil
import secrets
import uuid
from typing import Any, Dict, List, Optional, Tuple
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import distance_transform_edt

from core.caching import get_cache
from core.inspection import emit_inspection, inspection_enabled
from core.config import DEFAULT_FLUX_KLEIN_PROMPT, DEFAULT_FLUX_KONTEXT_PROMPT
from core.device import empty_cache, get_best_device, get_best_dtype
from core.ml.model_manager import get_model_manager
from utils.logging import log_message

# Blur Parameters
BLUR_SCALE_FACTOR = (
    0.1  # Multiplier for bounding box dimensions to calculate blur radius
)
MIN_BLUR_RADIUS = 1  # Minimum blur radius in pixels
MAX_BLUR_RADIUS = 10  # Maximum blur radius in pixels

# Inpainting Parameters
FLUX_GUIDANCE_SCALE = 2.5  # Flux Kontext guidance scale
CONTEXT_PADDING_RATIO = 0.5  # Context padding is 50% of detection size
MAX_CONTEXT_PADDING = 80  # Context padding capped at 80 pixels


def _capture_flux_input(model, image, mask, bbox, seed, cached=False, **metadata):
    """Capture actual inference input and final blend mask only when observing."""
    if not inspection_enabled():
        return None
    request_id = uuid.uuid4().hex
    mask_array = mask.detach().float().cpu().numpy().squeeze()
    mask_image = Image.fromarray(np.rint(np.clip(mask_array, 0, 1) * 255).astype(np.uint8))
    emit_inspection("flux_input", request_id=request_id, model=model, image=image,
                    mask=mask_image, bbox=bbox, seed=seed, cached=cached, **metadata)
    return request_id


def _capture_flux_output(request_id, image, cached=False):
    if request_id is not None:
        emit_inspection("flux_output", request_id=request_id, image=image, cached=cached)

# Luminance correction is only allowed when the Flux edge visibly disagrees
# with the untouched pixels immediately outside the inpaint mask.
EDGE_LUMINANCE_TRIGGER_DELTA = 3.0
EDGE_LUMINANCE_MIN_IMPROVEMENT = 0.2
EDGE_LUMINANCE_MIN_EDGE_PIXELS = 1
EDGE_LUMINANCE_SAMPLE_INSET = 1
EDGE_LUMINANCE_EVAL_INSET = 3
EDGE_LUMINANCE_EVAL_RADIUS = 2
EDGE_LUMINANCE_INSIDE_TRIM_PERCENT = 20.0
EDGE_LUMINANCE_INSIDE_SCORE_WEIGHT = 2.0
EDGE_LUMINANCE_INSIDE_WORSEN_TOLERANCE = 0.25
EDGE_LUMINANCE_MAX_FINAL_EDGE_DELTA = 5.0
EDGE_LUMINANCE_INSIDE_MAX_SOURCE_DIFF = 35.0
EDGE_LUMINANCE_INSIDE_BOUNDARY_BAND = 4
EDGE_LUMINANCE_INSIDE_BOUNDARY_TOLERANCE = 40.0
EDGE_LUMINANCE_INSIDE_MIN_PIXELS = 32
EDGE_LUMINANCE_INSIDE_MIN_VALID_RATIO = 0.02
EDGE_LUMINANCE_EXTREME_LOW = 6
EDGE_LUMINANCE_EXTREME_HIGH = 249


def _prompt_value_to_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu")
    if isinstance(value, tuple):
        return tuple(_prompt_value_to_cpu(item) for item in value)
    if isinstance(value, list):
        return [_prompt_value_to_cpu(item) for item in value]
    if isinstance(value, dict):
        return {key: _prompt_value_to_cpu(item) for key, item in value.items()}
    return value


def _prompt_value_to_device(value, device: torch.device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_prompt_value_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [_prompt_value_to_device(item, device) for item in value]
    if isinstance(value, dict):
        return {
            key: _prompt_value_to_device(item, device) for key, item in value.items()
        }
    return value


def _pipeline_execution_device(pipeline, fallback: torch.device) -> torch.device:
    execution_device = getattr(pipeline, "_execution_device", None)
    if execution_device is None:
        return fallback
    return torch.device(execution_device)


def _encode_flux_prompt(pipeline, prompt: str, device: torch.device):
    try:
        encoded = pipeline.encode_prompt(prompt=prompt, prompt_2=None, device=device)
    except TypeError:
        encoded = pipeline.encode_prompt(prompt=prompt, device=device)

    if not isinstance(encoded, tuple) or len(encoded) < 2:
        raise RuntimeError("Flux prompt encoder returned an unexpected result.")

    return encoded[0], encoded[1]


def _flux_prompt_kwargs(
    prompt_embeds, pooled_prompt_embeds, include_pooled: bool = True
) -> Dict:
    kwargs = {"prompt_embeds": prompt_embeds}
    if include_pooled and pooled_prompt_embeds is not None:
        kwargs["pooled_prompt_embeds"] = pooled_prompt_embeds
    return kwargs


def _resolve_flux_seed(seed: int) -> tuple[int, bool]:
    try:
        seed_int = int(seed)
    except (TypeError, ValueError):
        seed_int = 1
    if seed_int < 0:
        return secrets.randbelow(2**63), True
    return seed_int % (2**63), False


class FluxKontextInpainter:
    """Inpainter using Flux Kontext models for text removal."""

    def __init__(
        self,
        device: Optional[torch.device] = None,
        huggingface_token: str = "",
        num_inference_steps: int = 8,
        residual_diff_threshold: float = 0.15,
        backend: str = "nunchaku",
        cpu_offload: bool = True,
        low_vram: bool = False,
        prompt: str = DEFAULT_FLUX_KONTEXT_PROMPT,
    ):
        """Initialize the Flux Kontext Inpaint class.

        Args:
            device: PyTorch device to use. Auto-detects if None.
            huggingface_token: HuggingFace token for model downloads (Nunchaku only).
            num_inference_steps: Number of denoising steps for inference.
            residual_diff_threshold: Residual diff threshold for Flux caching (Nunchaku only).
            backend: 'nunchaku' (CUDA + Nunchaku + HF token) or 'sdnq' (cross-platform).
            cpu_offload: If True, keep model weights in system RAM when supported.
            low_vram: If True, request the lowest-VRAM offload mode.
            prompt: Text instruction used for Flux Kontext inpainting.
        """
        self.DEVICE = device if device is not None else get_best_device()
        self.DTYPE = get_best_dtype(self.DEVICE)
        self.huggingface_token = huggingface_token
        self.num_inference_steps = num_inference_steps
        self.residual_diff_threshold = residual_diff_threshold
        self.backend = backend
        self.cpu_offload = cpu_offload
        self.low_vram = low_vram
        self.manager = get_model_manager()
        self.cache = get_cache()

        # Preferred resolutions for optimal Flux performance
        self.PREFERED_KONTEXT_RESOLUTIONS = [
            (672, 1568),
            (688, 1504),
            (720, 1456),
            (752, 1392),
            (800, 1328),
            (832, 1248),
            (880, 1184),
            (944, 1104),
            (1024, 1024),
            (1104, 944),
            (1184, 880),
            (1248, 832),
            (1328, 800),
            (1392, 752),
            (1456, 720),
            (1504, 688),
            (1568, 672),
        ]

        self.pipeline = None
        self.transformer = None
        self.text_encoder_2 = None
        self._prompt_embeds_cpu = None
        self._pooled_prompt_embeds_cpu = None

        # Fixed parameters optimized for text removal
        self.guidance_scale = FLUX_GUIDANCE_SCALE
        self.prompt = (prompt or "").strip() or DEFAULT_FLUX_KONTEXT_PROMPT
        self.context_padding_ratio = CONTEXT_PADDING_RATIO
        self.max_context_padding = MAX_CONTEXT_PADDING

    def load_models(self):
        """Load Flux Kontext models via model manager."""
        if self.pipeline is not None:
            return

        if self.backend == "sdnq":
            # SDNQ: cross-platform, no token required
            self.pipeline = self.manager.load_flux_kontext_sdnq(
                cpu_offload=self.cpu_offload,
                low_vram=self.low_vram,
                verbose=True,
            )
            # SDNQ owns its transformer/text encoder through the pipeline.
            self.transformer = None
            self.text_encoder_2 = None
        else:
            # Nunchaku: CUDA-only, requires token
            if self.huggingface_token:
                self.manager.set_flux_hf_token(self.huggingface_token)

            self.manager.set_flux_residual_diff_threshold(self.residual_diff_threshold)

            self.transformer, self.text_encoder_2, self.pipeline = (
                self.manager.load_flux_models(
                    cpu_offload=self.cpu_offload,
                    low_vram=self.low_vram,
                    verbose=True,
                )
            )

    def unload_models(self):
        """Unload Flux.1 Kontext models via model manager to free up memory."""
        self.pipeline = None
        self.transformer = None
        self.text_encoder_2 = None
        self._prompt_embeds_cpu = None
        self._pooled_prompt_embeds_cpu = None

        if self.backend == "sdnq":
            self.manager.unload_flux_kontext_sdnq_models()
        else:
            self.manager.unload_flux_kontext_models()

    def _get_prompt_embeddings(self, device: torch.device, verbose: bool = False):
        if self._prompt_embeds_cpu is None:
            log_message("  - Encoding Flux prompt embeddings", verbose=verbose)
            prompt_embeds, pooled_prompt_embeds = _encode_flux_prompt(
                self.pipeline, self.prompt, device
            )
            self._prompt_embeds_cpu = _prompt_value_to_cpu(prompt_embeds)
            self._pooled_prompt_embeds_cpu = _prompt_value_to_cpu(pooled_prompt_embeds)
        else:
            log_message("  - Reusing Flux prompt embeddings", verbose=verbose)

        return (
            _prompt_value_to_device(self._prompt_embeds_cpu, device),
            _prompt_value_to_device(self._pooled_prompt_embeds_cpu, device),
        )

    def convert_mask_to_tensor(self, mask_np):
        """Convert a numpy mask to the tensor format expected by the pipeline.

        Args:
            mask_np: Numpy mask array (H, W) with True/False values

        Returns:
            torch.Tensor: Mask tensor in CHW format (1.0 for areas to keep, 0.0 for areas to inpaint)
        """
        # Invert mask: True = inpaint (0.0), False = keep (1.0)
        mask_float = mask_np.astype(np.float32)
        mask_inverted = 1.0 - mask_float
        mask_tensor = torch.from_numpy(mask_inverted).unsqueeze(0)

        return mask_tensor

    def flux_kontext_image_scale(self, image_pil):
        """Find the closest preferred resolution and resize the image.

        Args:
            image_pil (PIL.Image): Input image to scale

        Returns:
            PIL.Image: Scaled image at the closest preferred resolution
        """
        w_in, h_in = image_pil.size
        if w_in == 0 or h_in == 0:
            return image_pil

        ar = w_in / h_in
        # Find resolution with minimum aspect ratio difference
        _, w_opt, h_opt = min(
            (abs(ar - w / h), w, h) for (w, h) in self.PREFERED_KONTEXT_RESOLUTIONS
        )

        log_message(
            f"  - Original image size: {w_in}x{h_in} (AR: {ar:.2f})", always_print=True
        )
        log_message(
            f"  - Scaling to nearest preferred resolution: {w_opt}x{h_opt}",
            always_print=True,
        )

        if (w_in, h_in) == (w_opt, h_opt):
            return image_pil

        # Use LANCZOS for high-quality downscaling
        image_scaled = image_pil.resize((w_opt, h_opt), Image.Resampling.LANCZOS)

        return image_scaled

    def compute_mask_bbox_aspect_ratio(
        self,
        mask_chw,
        padding,
        blur_radius,
        target_ar=None,
        transpose=False,
        preferred_resolutions=None,
        verbose=False,
    ):
        """Compute an optimized bounding box for the mask with aspect ratio adjustment.

        Args:
            mask_chw (torch.Tensor): Input mask tensor in CHW format
            padding (int): Padding around the mask bounding box
            blur_radius (int): Radius for edge blur effect
            target_ar (float, optional): Target aspect ratio
            transpose (bool): Whether to transpose the aspect ratio logic
            preferred_resolutions (list, optional): List of preferred resolutions
            verbose (bool): Whether to print verbose output

        Returns:
            tuple: (mask_for_composite, x, y, width, height)
        """
        if mask_chw.dim() == 4:
            mask = mask_chw[0, 0]
        else:
            mask = mask_chw[0]

        H, W = mask.shape[0], mask.shape[1]
        hard = mask.clone().unsqueeze(0)
        if blur_radius > 0:
            # Create smooth falloff at mask edges for better blending
            m_bool = hard[0].cpu().to(torch.float32).numpy().astype(bool)
            d_out = distance_transform_edt(~m_bool)
            d_in = distance_transform_edt(m_bool)
            alpha = np.zeros_like(d_out, np.float32)
            alpha[d_in > 0] = 1.0
            ramp = np.clip(1.0 - (d_out / blur_radius), 0.0, 1.0)
            alpha[d_out > 0] = ramp[d_out > 0]
            mask_blur_full = torch.from_numpy(alpha)[None, ...].to(hard.device)
        else:
            mask_blur_full = hard.clone()

        ys, xs = torch.where(hard[0] > 0)
        if len(ys) == 0:
            return (
                torch.zeros((1, H, W), device=mask_chw.device, dtype=mask_chw.dtype),
                0,
                0,
                W,
                H,
            )

        x1 = max(0, int(xs.min()) - padding)
        x2 = min(W, int(xs.max()) + 1 + padding)
        y1 = max(0, int(ys.min()) - padding)
        y2 = min(H, int(ys.max()) + 1 + padding)
        w0 = x2 - x1
        h0 = y2 - y1

        if preferred_resolutions:
            if h0 == 0:
                initial_ar = W / H
            else:
                initial_ar = w0 / h0
            log_message(
                f"  - Initial mask bounding box AR: {initial_ar:.2f}",
                verbose=verbose,
            )

            # Snap to closest preferred aspect ratio
            _, w_opt, h_opt = min(
                (abs(initial_ar - w / h), w, h) for (w, h) in preferred_resolutions
            )
            ar = w_opt / h_opt
            log_message(
                f"  - Snapping to closest preferred AR: {ar:.2f} ({w_opt}x{h_opt})",
                verbose=verbose,
            )
        else:
            ar = target_ar

        req_w = math.ceil(h0 * ar)
        req_h = math.floor(w0 / ar)

        new_x1, new_x2 = x1, x2
        new_y1, new_y2 = y1, y2

        flush_left = x1 == 0
        flush_right = x2 == W
        flush_top = y1 == 0
        flush_bot = y2 == H

        if not transpose:
            if req_w > w0:
                target_w = min(W, req_w)
                delta = target_w - w0
                if flush_right:
                    new_x1, new_x2 = W - target_w, W
                elif flush_left:
                    new_x1, new_x2 = 0, target_w
                else:
                    off = delta // 2
                    new_x1 = max(0, x1 - off)
                    new_x2 = new_x1 + target_w
                    if new_x2 > W:
                        new_x2 = W
                        new_x1 = W - target_w

            elif req_h > h0:
                target_h = min(H, req_h)
                delta = target_h - h0
                if flush_bot:
                    new_y1, new_y2 = H - target_h, H
                elif flush_top:
                    new_y1, new_y2 = 0, target_h
                else:
                    off = delta // 2
                    new_y1 = max(0, y1 - off)
                    new_y2 = new_y1 + target_h
                    if new_y2 > H:
                        new_y2 = H
                        new_y1 = H - target_h

        else:  # Transpose logic
            if req_h > h0:
                target_h = min(H, req_h)
                delta = target_h - h0
                if flush_bot:
                    new_y1, new_y2 = H - target_h, H
                elif flush_top:
                    new_y1, new_y2 = 0, target_h
                else:
                    off = delta // 2
                    new_y1 = max(0, y1 - off)
                    new_y2 = new_y1 + target_h
                    if new_y2 > H:
                        new_y2 = H
                        new_y1 = H - target_h

            elif req_w > w0:
                target_w = min(W, req_w)
                delta = target_w - w0
                if flush_right:
                    new_x1, new_x2 = W - target_w, W
                elif flush_left:
                    new_x1, new_x2 = 0, target_w
                else:
                    off = delta // 2
                    new_x1 = max(0, x1 - off)
                    new_x2 = new_x1 + target_w
                    if new_x2 > W:
                        new_x2 = W
                        new_x1 = W - target_w

        final_w = new_x2 - new_x1
        final_h = new_y2 - new_y1

        # Return cropped mask for compositing
        mask_for_composite = mask_blur_full[:, new_y1:new_y2, new_x1:new_x2]

        return (
            mask_for_composite.to(mask_chw.device, dtype=mask_chw.dtype),
            int(new_x1),
            int(new_y1),
            int(final_w),
            int(final_h),
        )

    def image_alpha_fix(self, destination, source):
        """Ensure destination and source tensors have compatible channel dimensions.

        Args:
            destination (torch.Tensor): Destination tensor
            source (torch.Tensor): Source tensor

        Returns:
            tuple: (destination, source) with compatible dimensions
        """
        dest_channels = destination.shape[-1]
        source_channels = source.shape[-1]

        if dest_channels == source_channels:
            return destination, source

        if dest_channels > source_channels:
            # Pad source to match destination's channel count
            padding = torch.ones(
                (*source.shape[:-1], dest_channels - source_channels),
                device=source.device,
                dtype=source.dtype,
            )
            source = torch.cat([source, padding], dim=-1)
        else:  # source_channels > dest_channels
            # Truncate source to match destination's channel count
            source = source[..., :dest_channels]

        return destination, source

    def repeat_to_batch_size(self, tensor, batch_size):
        """Adjust tensor batch size by repeating or truncating as needed.

        Args:
            tensor (torch.Tensor): Input tensor
            batch_size (int): Target batch size

        Returns:
            torch.Tensor: Tensor with the specified batch size
        """
        if tensor.shape[0] > batch_size:
            return tensor[:batch_size]
        elif tensor.shape[0] < batch_size:
            return tensor.repeat(batch_size, 1, 1, 1)
        return tensor

    def composite(
        self, destination, source, x, y, mask=None, multiplier=1, resize_source=False
    ):
        """Composite source image onto destination at specified coordinates.

        Args:
            destination (torch.Tensor): Destination image tensor
            source (torch.Tensor): Source image tensor
            x (int): X coordinate for placement
            y (int): Y coordinate for placement
            mask (torch.Tensor, optional): Alpha mask for blending
            multiplier (int): Coordinate multiplier
            resize_source (bool): Whether to resize source to match destination

        Returns:
            torch.Tensor: Composited image tensor
        """
        source = source.to(destination.device)
        if resize_source:
            source = torch.nn.functional.interpolate(
                source,
                size=(destination.shape[2], destination.shape[3]),
                mode="bilinear",
            )

        source = self.repeat_to_batch_size(source, destination.shape[0])

        x = max(
            -source.shape[3] * multiplier, min(x, destination.shape[3] * multiplier)
        )
        y = max(
            -source.shape[2] * multiplier, min(y, destination.shape[2] * multiplier)
        )

        left, top = (x // multiplier, y // multiplier)

        if mask is None:
            mask = torch.ones_like(source)
        else:
            mask = mask.to(destination.device, copy=True)
            mask = torch.nn.functional.interpolate(
                mask.reshape((-1, 1, mask.shape[-2], mask.shape[-1])),
                size=(source.shape[2], source.shape[3]),
                mode="bilinear",
            )
            mask = self.repeat_to_batch_size(mask, source.shape[0])

        visible_width = max(0, min(source.shape[3], destination.shape[3] - left))
        visible_height = max(0, min(source.shape[2], destination.shape[2] - top))

        if visible_width == 0 or visible_height == 0:
            return destination

        source_portion = source[:, :, :visible_height, :visible_width]
        mask_portion = mask[:, :, :visible_height, :visible_width]
        inverse_mask_portion = torch.ones_like(mask_portion) - mask_portion

        destination_portion = destination[
            :, :, top : top + visible_height, left : left + visible_width
        ]
        # Alpha blend source and destination using mask
        blended_portion = (source_portion * mask_portion) + (
            destination_portion * inverse_mask_portion
        )
        destination[:, :, top : top + visible_height, left : left + visible_width] = (
            blended_portion
        )

        return destination

    def image_composite_masked(
        self, destination, source, x, y, resize_source, mask=None
    ):
        """Wrapper function that handles channel dimension compatibility.

        Args:
            destination (torch.Tensor): Destination image tensor
            source (torch.Tensor): Source image tensor
            x (int): X coordinate for placement
            y (int): Y coordinate for placement
            resize_source (bool): Whether to resize source to match destination
            mask (torch.Tensor, optional): Alpha mask for blending

        Returns:
            torch.Tensor: Composited image tensor
        """
        destination, source = self.image_alpha_fix(destination, source)
        destination = destination.clone().movedim(-1, 1)
        output = self.composite(
            destination, source.movedim(-1, 1), x, y, mask, 1, resize_source
        ).movedim(1, -1)
        return output

    def inpaint_mask(
        self,
        image_pil: Image.Image,
        mask_np: np.ndarray,
        seed: int = 1,
        verbose: bool = False,
        ocr_params: Optional[Dict] = None,
        strict_mask_clipping: bool = False,
        composite_clip_bbox: Optional[Tuple[int, int, int, int]] = None,
        luminance_match_masks: Optional[List[np.ndarray]] = None,
    ) -> Image.Image:
        """Inpaint a specific mask region in the image.

        Args:
            image_pil: PIL Image to inpaint
            mask_np: Numpy mask array (H, W) with True for areas to inpaint
            seed: Random seed for inference
            verbose: Whether to print verbose output
            ocr_params: Optional OCR parameters dict for cache key generation
            strict_mask_clipping: When True, ensure compositing is limited to the
                original mask extent (no bleed from padding/blur)
            composite_clip_bbox: Optional (x1, y1, x2, y2) bbox to clip the final
                composite mask to, in original image coordinates.
            luminance_match_masks: Accepted for grouped Flux API compatibility.
                Flux Kontext/Nunchaku does not apply per-region luminance matching.

        Returns:
            PIL.Image: The inpainted image
        """
        mask_np = np.asarray(mask_np)
        if mask_np.dtype != bool:
            mask_np = mask_np.astype(bool)

        if not np.any(mask_np):
            return image_pil

        generator_seed, random_seed_requested = _resolve_flux_seed(seed)
        cache_seed = -1 if random_seed_requested else generator_seed
        if random_seed_requested:
            log_message(
                f"  - Random Flux seed selected: {generator_seed}",
                verbose=verbose,
            )

        log_message(
            "  - Computing optimized mask bounding box with blur and aspect ratio...",
            verbose=verbose,
        )

        ys, xs = np.where(mask_np)
        if len(ys) == 0 or len(xs) == 0:
            return image_pil

        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())

        bbox_width = x_max - x_min
        bbox_height = y_max - y_min

        padding_pixels = int(max(bbox_width, bbox_height) * self.context_padding_ratio)
        padding = min(padding_pixels, self.max_context_padding)
        log_message(
            f"  - Proportional context padding: {padding_pixels}px, capped to: {padding}px",
            verbose=verbose,
        )

        blur_radius = int(max(bbox_width, bbox_height) * BLUR_SCALE_FACTOR)
        blur_radius = max(
            MIN_BLUR_RADIUS, min(blur_radius, MAX_BLUR_RADIUS)
        )  # clamp between MIN and MAX
        log_message(f"  - Dynamic blur radius set to: {blur_radius}", verbose=verbose)

        mask_tensor = (
            torch.from_numpy(mask_np.astype(np.float32)).unsqueeze(0).unsqueeze(0)
        )

        mask_for_composite, x, y, width, height = self.compute_mask_bbox_aspect_ratio(
            mask_chw=mask_tensor,
            padding=padding,
            blur_radius=blur_radius,
            preferred_resolutions=self.PREFERED_KONTEXT_RESOLUTIONS,
            transpose=False,
            verbose=verbose,
        )

        # Quantize bbox to improve cache stability against minor detection jitter
        quant = 2
        img_h, img_w = mask_np.shape
        qx1 = max(0, min(img_w, int(round(x / quant) * quant)))
        qy1 = max(0, min(img_h, int(round(y / quant) * quant)))
        qx2 = max(qx1 + 1, min(img_w, int(round((x + width) / quant) * quant)))
        qy2 = max(qy1 + 1, min(img_h, int(round((y + height) / quant) * quant)))
        qwidth = max(1, qx2 - qx1)
        qheight = max(1, qy2 - qy1)

        # Adjust mask_for_composite to the quantized bbox via pad/crop
        dx_left = x - qx1
        dy_top = y - qy1
        dx_right = (qx1 + qwidth) - (x + width)
        dy_bottom = (qy1 + qheight) - (y + height)

        if dx_left > 0 or dx_right > 0 or dy_top > 0 or dy_bottom > 0:
            pad_l = max(dx_left, 0)
            pad_r = max(dx_right, 0)
            pad_t = max(dy_top, 0)
            pad_b = max(dy_bottom, 0)
            mask_for_composite = torch.nn.functional.pad(
                mask_for_composite, (pad_l, pad_r, pad_t, pad_b)
            )

        if dx_left < 0:
            mask_for_composite = mask_for_composite[:, :, -dx_left:]
        if dy_top < 0:
            mask_for_composite = mask_for_composite[:, -dy_top:, :]
        if mask_for_composite.shape[-1] > qwidth:
            mask_for_composite = mask_for_composite[:, :, :qwidth]
        if mask_for_composite.shape[-2] > qheight:
            mask_for_composite = mask_for_composite[:, :qheight, :]

        x, y, width, height = qx1, qy1, qwidth, qheight

        if strict_mask_clipping:
            original_mask_crop = mask_tensor[0, 0, y : y + height, x : x + width]
            mask_for_composite = mask_for_composite * original_mask_crop

        if composite_clip_bbox is not None:
            clip_x1, clip_y1, clip_x2, clip_y2 = composite_clip_bbox

            img_h, img_w = mask_np.shape
            clip_x1 = max(0, min(img_w, clip_x1))
            clip_x2 = max(0, min(img_w, clip_x2))
            clip_y1 = max(0, min(img_h, clip_y1))
            clip_y2 = max(0, min(img_h, clip_y2))

            start_x = max(0, clip_x1 - x)
            end_x = min(width, clip_x2 - x)
            start_y = max(0, clip_y1 - y)
            end_y = min(height, clip_y2 - y)

            if end_x <= start_x or end_y <= start_y:
                mask_for_composite = torch.zeros_like(mask_for_composite)
            else:
                clipped_mask = torch.zeros_like(mask_for_composite)
                clipped_mask[:, start_y:end_y, start_x:end_x] = mask_for_composite[
                    :, start_y:end_y, start_x:end_x
                ]
                mask_for_composite = clipped_mask

        log_message(
            f"  - Optimized bbox found at ({x}, {y}) with size {width}x{height}",
            verbose=verbose,
        )

        image_cropped_pil = image_pil.crop((x, y, x + width, y + height))
        mask_crop_np = mask_np[y : y + height, x : x + width]

        cache_params = {
            "bbox": (x, y, width, height),
            "padding": padding,
            "blur": blur_radius,
        }
        if strict_mask_clipping:
            cache_params["strict_clip"] = True
        if composite_clip_bbox is not None:
            cache_params["clip_bbox"] = tuple(composite_clip_bbox)
        if ocr_params:
            cache_params.update(ocr_params)

        cache_key = None
        cached_patch = None
        if self.cache.should_use_inpaint_cache(cache_seed):
            # Downsample mask signature to reduce sensitivity to minor jitter
            if mask_crop_np.size > 0:
                sig_h = min(64, max(4, mask_crop_np.shape[0]))
                sig_w = min(64, max(4, mask_crop_np.shape[1]))
                mask_sig = (
                    torch.from_numpy(mask_crop_np.astype(np.float32))
                    .unsqueeze(0)
                    .unsqueeze(0)
                )
                mask_sig = torch.nn.functional.interpolate(
                    mask_sig, size=(sig_h, sig_w), mode="bilinear", align_corners=False
                )
                mask_sig_np = (mask_sig > 0.5).cpu().numpy().astype(np.uint8)[0, 0]
            else:
                mask_sig_np = mask_crop_np

            cache_key = self.cache.get_inpaint_cache_key(
                image_cropped_pil,
                mask_sig_np,
                cache_seed,
                self.num_inference_steps,
                self.residual_diff_threshold,
                self.guidance_scale,
                self.prompt,
                cache_params,
            )
            cached_patch = self.cache.get_inpainted_image(cache_key)
            if cached_patch is not None:
                log_message("  - Using cached inpainting patch", verbose=verbose)

        patch_pil = cached_patch

        if patch_pil is None:
            self.load_models()

            if self.pipeline is None:
                log_message(
                    "Warning: Flux Kontext pipeline not available. Skipping inpainting.",
                    always_print=True,
                )
                return image_pil

            image_scaled_for_inference_pil = self.flux_kontext_image_scale(
                image_cropped_pil
            )
            inference_width, inference_height = image_scaled_for_inference_pil.size

            if image_scaled_for_inference_pil.mode == "RGBA":
                image_scaled_for_inference_pil = image_scaled_for_inference_pil.convert(
                    "RGB"
                )

            log_message("  - Running inference...", verbose=verbose)

            required_area = inference_width * inference_height
            diagnostic_id = _capture_flux_input(
                f"Flux Kontext ({self.backend})", image_scaled_for_inference_pil,
                mask_for_composite, (x, y, x + width, y + height), generator_seed,
            )

            # CPU offload moves weights between devices; serialize access across threads
            with self.manager.flux_inference_lock:
                if self.backend == "sdnq":
                    with torch.inference_mode():
                        gen_device = "cpu" if self.low_vram else self.DEVICE
                        gen = torch.Generator(device=gen_device).manual_seed(
                            generator_seed
                        )
                        prompt_device = _pipeline_execution_device(
                            self.pipeline, self.DEVICE
                        )
                        prompt_embeds, pooled_prompt_embeds = (
                            self._get_prompt_embeddings(prompt_device, verbose=verbose)
                        )
                        out = self.pipeline(
                            **_flux_prompt_kwargs(prompt_embeds, pooled_prompt_embeds),
                            image=image_scaled_for_inference_pil,
                            width=inference_width,
                            height=inference_height,
                            num_inference_steps=self.num_inference_steps,
                            guidance_scale=self.guidance_scale,
                            generator=gen,
                            output_type="pt",
                            max_area=required_area,
                        )
                        img = out.images[0]
                        torch.nan_to_num_(img, nan=0.0, posinf=1.0, neginf=0.0)
                        img.clamp_(0, 1)
                        generated_patch_pil = Image.fromarray(
                            (
                                img.mul(255)
                                .round()
                                .to(torch.uint8)
                                .permute(1, 2, 0)
                                .cpu()
                                .numpy()
                            )
                        )
                else:
                    nunchaku_cpu_offload = self.cpu_offload
                    should_encode_prompt = self._prompt_embeds_cpu is None
                    if should_encode_prompt:
                        self.pipeline.text_encoder_2.to(self.DEVICE)

                    prompt_embeds, pooled_prompt_embeds = self._get_prompt_embeddings(
                        self.DEVICE, verbose=verbose
                    )

                    if should_encode_prompt and nunchaku_cpu_offload:
                        self.pipeline.text_encoder_2.to("cpu")
                        empty_cache(self.DEVICE)

                    self.pipeline.transformer.to(self.DEVICE)

                    with torch.inference_mode():
                        gen = torch.Generator(device=self.DEVICE).manual_seed(
                            generator_seed
                        )
                        out = self.pipeline(
                            **_flux_prompt_kwargs(prompt_embeds, pooled_prompt_embeds),
                            image=image_scaled_for_inference_pil,
                            width=inference_width,
                            height=inference_height,
                            num_inference_steps=self.num_inference_steps,
                            guidance_scale=self.guidance_scale,
                            generator=gen,
                            output_type="pt",
                            max_area=required_area,
                        )
                        img = out.images[0]
                        torch.nan_to_num_(img, nan=0.0, posinf=1.0, neginf=0.0)
                        img.clamp_(0, 1)
                        generated_patch_pil = Image.fromarray(
                            (
                                img.mul(255)
                                .round()
                                .to(torch.uint8)
                                .permute(1, 2, 0)
                                .cpu()
                                .numpy()
                            )
                        )

                    if nunchaku_cpu_offload:
                        self.pipeline.transformer.to("cpu")
                        empty_cache(self.DEVICE)

            _capture_flux_output(diagnostic_id, generated_patch_pil)
            patch_pil = generated_patch_pil.resize(
                (width, height), Image.Resampling.LANCZOS
            )

        if cached_patch is not None:
            diagnostic_id = _capture_flux_input(
                f"Flux Kontext ({self.backend})", image_cropped_pil, mask_for_composite,
                (x, y, x + width, y + height), generator_seed, cached=True,
            )
            _capture_flux_output(diagnostic_id, cached_patch, cached=True)

        dest_tensor = torch.from_numpy(
            np.asarray(image_pil, dtype=np.float32) / 255.0
        ).unsqueeze(0)
        src_tensor = torch.from_numpy(
            np.asarray(patch_pil, dtype=np.float32) / 255.0
        ).unsqueeze(0)

        composited_tensor = self.image_composite_masked(
            destination=dest_tensor,
            source=src_tensor,
            x=x,
            y=y,
            resize_source=False,
            mask=mask_for_composite,
        )

        composited_pil = Image.fromarray(
            (composited_tensor[0].cpu().numpy() * 255).astype("uint8")
        )

        if (
            self.cache.should_use_inpaint_cache(cache_seed)
            and cache_key is not None
            and cached_patch is None
        ):
            self.cache.set_inpainted_image(cache_key, patch_pil)

        return composited_pil


class FluxKleinInpainter:
    """Inpainter using Flux.2 Klein models for text removal.

    Unlike FluxKontextInpainter, this works on CPU/ROCm/MPS without Nunchaku.
    Uses FP8 quantized models for reduced memory usage.
    """

    # Parameters for Klein models (distilled, optimized)
    KLEIN_MAX_STEPS = 12  # Max steps for Klein models
    KLEIN_DEFAULT_STEPS = 4  # Recommended default
    KLEIN_GUIDANCE_SCALE = 1.0  # Fixed CFG for Klein
    KLEIN_PROMPT = DEFAULT_FLUX_KLEIN_PROMPT

    # Resolution constraints: 64x64 to 2048x2048, multiple of 16
    MIN_RESOLUTION = 64
    MAX_RESOLUTION = 2048
    RESOLUTION_MULTIPLE = 16
    MAX_INFERENCE_PIXELS = 4_000_000
    MAX_INFERENCE_ASPECT_RATIO = 8
    KLEIN_PADDING_MULTIPLIER = 2.0  # Double padding vs Kontext for more context

    def __init__(
        self,
        variant: str = "4b",
        device: Optional[torch.device] = None,
        huggingface_token: str = "",
        num_inference_steps: int = 4,
        cpu_offload: bool = True,
        low_vram: bool = False,
        luminance_correction: bool = True,
        upscale_small_crops: bool = True,
        verbose: bool = False,
        prompt: str = DEFAULT_FLUX_KLEIN_PROMPT,
        quality_retry=None,
        retry_cancel_check=None,
        quality_repair=None,
    ):
        """Initialize the Flux Klein Inpainter.

        Args:
            variant: Model variant - "9b" or "4b" (default: "4b")
            device: PyTorch device to use. Auto-detects if None.
            huggingface_token: HuggingFace token (required for 9B gated repo).
            num_inference_steps: Number of denoising steps (1-12, default: 4).
            cpu_offload: If True, keep most model weights in system RAM.
            low_vram: If True, use sequential CPU offload (slower but lower VRAM).
            luminance_correction: If True, match patch luminance to surrounding context.
            upscale_small_crops: If True, scale small crops to ~1MP before inference.
            verbose: Whether to print verbose logging.
            prompt: Text instruction used for Flux Klein inpainting.
        """
        self.variant = variant.lower()
        if self.variant not in ("9b", "4b"):
            raise ValueError(f"Invalid variant '{variant}'. Must be '9b' or '4b'.")

        self.num_inference_steps = num_inference_steps
        self.cpu_offload = cpu_offload
        self.low_vram = low_vram
        self.luminance_correction = luminance_correction
        self.upscale_small_crops = upscale_small_crops
        self.verbose = verbose
        self.prompt = (prompt or "").strip() or self.KLEIN_PROMPT
        self.quality_retry = quality_retry
        self.quality_repair = quality_repair
        self.retry_cancel_check = retry_cancel_check

        self.DEVICE = device if device is not None else get_best_device()
        self.DTYPE = get_best_dtype(self.DEVICE)
        self.huggingface_token = huggingface_token
        self.manager = get_model_manager()
        self.cache = get_cache()
        self.pipeline = None
        self._prompt_embeds_cpu = None
        self._pooled_prompt_embeds_cpu = None

    def load_models(self):
        """Load Flux Klein models via model manager."""
        if self.pipeline is not None:
            return

        if self.huggingface_token:
            self.manager.set_flux_hf_token(self.huggingface_token)

        if self.variant == "9b":
            self.pipeline = self.manager.load_flux_klein_9b(
                cpu_offload=self.cpu_offload,
                low_vram=self.low_vram,
                verbose=self.verbose,
            )
        else:
            self.pipeline = self.manager.load_flux_klein_4b(
                cpu_offload=self.cpu_offload,
                low_vram=self.low_vram,
                verbose=self.verbose,
            )

    def unload_models(self):
        """Unload Flux.2 Klein models via model manager to free up memory."""
        self.pipeline = None
        self._prompt_embeds_cpu = None
        self._pooled_prompt_embeds_cpu = None
        self.manager.unload_flux_klein_models()

    def _get_prompt_embeddings(self, device: torch.device, verbose: bool = False):
        if self._prompt_embeds_cpu is None:
            log_message("  - Encoding Flux.2 Klein prompt embeddings", verbose=verbose)
            prompt_embeds, pooled_prompt_embeds = _encode_flux_prompt(
                self.pipeline, self.prompt, device
            )
            self._prompt_embeds_cpu = _prompt_value_to_cpu(prompt_embeds)
            self._pooled_prompt_embeds_cpu = _prompt_value_to_cpu(pooled_prompt_embeds)
        else:
            log_message("  - Reusing Flux.2 Klein prompt embeddings", verbose=verbose)

        return (
            _prompt_value_to_device(self._prompt_embeds_cpu, device),
            _prompt_value_to_device(self._pooled_prompt_embeds_cpu, device),
        )

    def _generate_klein_patch(self, inference_image, mask, bbox, seed, target_size, verbose=False, source_crop=None,
                              crop_metadata=None):
        """Compare seeds against the same input; optionally repair failures first."""
        # Glyph wrappers enter here directly, without the base inpaint_mask's
        # eager load. Each page needs its own reference to the shared pipeline.
        if self.retry_cancel_check:
            self.retry_cancel_check()
        if self.pipeline is None:
            self.load_models()
        if self.pipeline is None:
            raise RuntimeError(f"Flux Klein {self.variant.upper()} pipeline unavailable after loading")
        from core.image.klein_quality import candidate_rank, score_klein_context
        policy = self.quality_retry
        retrying = policy is not None and policy.enabled
        repairing = self.quality_repair is not None and self.quality_repair.enabled
        scoring = retrying or repairing
        if repairing and policy is None:
            from core.image.klein_quality import KleinRetryPolicy
            policy = KleinRetryPolicy(enabled=False, selection="color_first")
        attempts = 1 + int(policy.max_retries) if retrying else 1
        region_id = uuid.uuid4().hex if scoring else None
        original = (source_crop if repairing and source_crop is not None
                    else inference_image.resize(target_size, Image.Resampling.LANCZOS))
        replacement = mask.detach().cpu().numpy().squeeze() > 0
        session = None
        if repairing:
            from core.image.klein_repair import RepairSession
            session = RepairSession(inference_image, original, replacement, policy, self.quality_repair,
                                    self.DEVICE, self.manager.flux_inference_lock, self.retry_cancel_check)
        best = None
        selection_reason = "single attempt"
        for attempt in range(attempts):
            if self.retry_cancel_check:
                self.retry_cancel_check()
            actual_seed = (seed + attempt) % (2**63)
            metadata = dict(quality_region=region_id, quality_attempt=attempt) if scoring else {}
            metadata.update(crop_metadata or {})
            request_id = _capture_flux_input(f"Flux Klein {self.variant}", inference_image,
                                            mask, bbox, actual_seed, **metadata)
            with self.manager.flux_inference_lock, torch.inference_mode():
                gen = torch.Generator(device=self.DEVICE).manual_seed(actual_seed)
                prompt_device = _pipeline_execution_device(self.pipeline, self.DEVICE)
                prompt_embeds, pooled_prompt_embeds = self._get_prompt_embeddings(
                    prompt_device, verbose=verbose or self.verbose)
                out = self.pipeline(
                    **_flux_prompt_kwargs(prompt_embeds, pooled_prompt_embeds, include_pooled=False),
                    image=inference_image, height=inference_image.height, width=inference_image.width,
                    guidance_scale=self.KLEIN_GUIDANCE_SCALE,
                    num_inference_steps=self.num_inference_steps, generator=gen)
                raw = out.images[0]
                _capture_flux_output(request_id, raw)
            patch = raw if raw.size == target_size else raw.resize(target_size, Image.Resampling.LANCZOS)
            metrics = score_klein_context(original, patch, replacement, policy) if scoring else None
            if scoring:
                emit_inspection("klein_quality", request_id=request_id, metrics=metrics)
            score = candidate_rank(metrics, policy) if metrics else (0.,)
            if best is None or score < best[0]:
                best = (score, patch, request_id, metrics, False)
            if not scoring or metrics["passed"] or not metrics["available"]:
                best = (score, patch, request_id, metrics, False)
                selection_reason = ("scoring unavailable" if metrics and not metrics["available"]
                                    else "passed" if scoring else "single attempt")
                break
            if session is not None:
                repaired, report, images = session.repair(patch)
                if repaired is not None:
                    after = score_klein_context(original, repaired, replacement, policy)
                    after["edge_passed"] = after["passed"]
                    after["passed"] = after["passed"] and report["pixels_after"]["passed"]
                    report["quality_after"] = after
                    repaired_score = candidate_rank(after, policy)
                    if best is None or repaired_score < best[0]:
                        best = (repaired_score, repaired, request_id, after, True)
                    if after["passed"]:
                        best = (repaired_score, repaired, request_id, after, True)
                        selection_reason = "passed after SAM repair"
                emit_inspection("klein_repair", request_id=request_id, report=report, images=images)
                if repaired is not None and report["quality_after"]["passed"]:
                    break
            selection_reason = "retry limit reached; kept best"
        if scoring:
            emit_inspection("klein_retry_selected", request_id=best[2], quality_region=region_id,
                            reason=selection_reason, warning=not best[3]["passed"],
                            unavailable=not best[3]["available"], selected_variant="repaired" if best[4] else "raw",
                            selected_quality=best[3], selection=policy.selection)
        return best[1], best[2], best[4]

    def _quantize_dimension(self, dim: int) -> int:
        """Quantize dimension to be a multiple of RESOLUTION_MULTIPLE within allowed range."""
        dim = max(self.MIN_RESOLUTION, min(self.MAX_RESOLUTION, dim))
        return (dim // self.RESOLUTION_MULTIPLE) * self.RESOLUTION_MULTIPLE

    def _expand_bounds_to_min_size(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        img_w: int,
        img_h: int,
    ) -> Tuple[int, int, int, int]:
        target_w = min(self.MIN_RESOLUTION, img_w)
        target_h = min(self.MIN_RESOLUTION, img_h)

        width = x2 - x1
        if width < target_w:
            extra = target_w - width
            x1 = max(0, x1 - extra // 2)
            x2 = min(img_w, x2 + extra - extra // 2)
            if x2 - x1 < target_w:
                if x1 == 0:
                    x2 = min(img_w, target_w)
                else:
                    x1 = max(0, img_w - target_w)

        height = y2 - y1
        if height < target_h:
            extra = target_h - height
            y1 = max(0, y1 - extra // 2)
            y2 = min(img_h, y2 + extra - extra // 2)
            if y2 - y1 < target_h:
                if y1 == 0:
                    y2 = min(img_h, target_h)
                else:
                    y1 = max(0, img_h - target_h)

        return x1, y1, x2, y2

    @staticmethod
    def _local_mask_signature_bbox(
        mask_np: np.ndarray,
    ) -> Optional[Tuple[int, int, int, int]]:
        ys, xs = np.where(mask_np)
        if xs.size == 0 or ys.size == 0:
            return None
        return (
            int(xs.min()),
            int(ys.min()),
            int(xs.max()) + 1,
            int(ys.max()) + 1,
        )

    def _compute_luminance_stats(
        self, image_np: np.ndarray, mask_np: np.ndarray
    ) -> Tuple[float, float]:
        """Compute mean and std of luminance (LAB L channel) for masked pixels.

        Args:
            image_np: RGB image array (H, W, 3), uint8
            mask_np: Boolean mask where True = pixels to include

        Returns:
            (mean, std) of L channel values (0-255 scale, cv2 LAB)
        """
        if not np.any(mask_np):
            return 127.5, 30.0  # Neutral fallback

        lab = cv2.cvtColor(image_np, cv2.COLOR_RGB2LAB)
        l_values = lab[:, :, 0][mask_np].astype(np.float32)

        return float(np.mean(l_values)), float(np.std(l_values)) + 1e-6

    @staticmethod
    def _extreme_tone_mask(image_np: np.ndarray) -> np.ndarray:
        """Protect pure manga black/white from luminance remapping."""
        rgb = np.asarray(image_np)
        if rgb.ndim != 3 or rgb.shape[2] < 3:
            return np.zeros(rgb.shape[:2], dtype=bool)
        rgb = rgb[:, :, :3]
        pure_black = np.all(rgb <= EDGE_LUMINANCE_EXTREME_LOW, axis=2)
        pure_white = np.all(rgb >= EDGE_LUMINANCE_EXTREME_HIGH, axis=2)
        return pure_black | pure_white

    def _edge_luminance_boundary_masks(
        self,
        correction_mask: np.ndarray,
        all_inpaint_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        side_masks = self._rect_side_luminance_boundary_masks(
            correction_mask, all_inpaint_mask
        )
        if not side_masks:
            mask = np.asarray(correction_mask).astype(bool)
            return np.zeros_like(mask), np.zeros_like(mask)
        inner_edge = np.zeros_like(np.asarray(correction_mask).astype(bool))
        outer_edge = np.zeros_like(inner_edge)
        for _, side_inner, side_outer in side_masks:
            inner_edge |= side_inner
            outer_edge |= side_outer
        return inner_edge, outer_edge

    @staticmethod
    def _center_point(start: int, end: int) -> int:
        length = max(0, int(end) - int(start))
        if length <= 0:
            return int(start)
        return int(start) + (length - 1) // 2

    @classmethod
    def _rect_side_luminance_sample_masks(
        cls,
        correction_mask: np.ndarray,
        inset: int,
    ) -> List[Tuple[str, np.ndarray]]:
        mask = np.asarray(correction_mask).astype(bool)
        if not np.any(mask):
            return []

        ys, xs = np.where(mask)
        if ys.size == 0 or xs.size == 0:
            return []
        x1 = int(xs.min())
        x2 = int(xs.max()) + 1
        y1 = int(ys.min())
        y2 = int(ys.max()) + 1
        if x2 <= x1 or y2 <= y1:
            return []

        inset = max(0, int(inset))
        x_center = cls._center_point(x1, x2)
        y_center = cls._center_point(y1, y2)
        sides: List[Tuple[str, np.ndarray]] = []

        def add_point(
            name: str,
            point_y: int,
            point_x: int,
        ) -> None:
            if not mask[point_y, point_x]:
                return
            point_mask = np.zeros_like(mask)
            point_mask[point_y, point_x] = True
            sides.append((name, point_mask))

        if y1 + inset < y2:
            add_point("top", y1 + inset, x_center)
        if x2 - 1 - inset >= x1:
            add_point("right", y_center, x2 - 1 - inset)
        if y2 - 1 - inset >= y1:
            add_point("bottom", y2 - 1 - inset, x_center)
        if x1 + inset < x2:
            add_point("left", y_center, x1 + inset)

        return sides

    @staticmethod
    def _rect_side_luminance_boundary_masks(
        correction_mask: np.ndarray,
        all_inpaint_mask: Optional[np.ndarray] = None,
    ) -> List[Tuple[str, np.ndarray, np.ndarray]]:
        return [
            (name, side_mask, side_mask.copy())
            for name, side_mask in FluxKleinInpainter._rect_side_luminance_sample_masks(
                correction_mask, EDGE_LUMINANCE_SAMPLE_INSET
            )
        ]

    @staticmethod
    def _edge_luminance_score_from_values(
        inner_l: np.ndarray,
        outer_l: np.ndarray,
    ) -> Tuple[float, Dict[str, float]]:
        inner_l = np.asarray(inner_l, dtype=np.float32)
        outer_l = np.asarray(outer_l, dtype=np.float32)
        inner_mean = float(np.mean(inner_l))
        outer_mean = float(np.mean(outer_l))
        inner_median = float(np.median(inner_l))
        outer_median = float(np.median(outer_l))
        inner_std = float(np.std(inner_l)) + 1e-6
        outer_std = float(np.std(outer_l)) + 1e-6
        score = float(abs(outer_mean - inner_mean))
        mean_delta = float(outer_mean - inner_mean)
        median_delta = float(outer_median - inner_median)
        return float(score), {
            "inner_mean": inner_mean,
            "outer_mean": outer_mean,
            "inner_median": inner_median,
            "outer_median": outer_median,
            "inner_std": inner_std,
            "outer_std": outer_std,
            "mean_delta": mean_delta,
            "median_delta": median_delta,
        }

    def _edge_luminance_side_stats(
        self,
        generated_np: np.ndarray,
        original_np: np.ndarray,
        correction_mask: np.ndarray,
        all_inpaint_mask: Optional[np.ndarray] = None,
    ) -> List[Dict[str, Any]]:
        side_masks = self._rect_side_luminance_boundary_masks(
            correction_mask, all_inpaint_mask
        )
        if not side_masks:
            return []

        protected_extreme = self._extreme_tone_mask(generated_np)
        candidate_side_masks = self._rect_side_luminance_sample_masks(
            correction_mask, EDGE_LUMINANCE_SAMPLE_INSET
        )
        valid_candidate_sides = {
            name
            for name, candidate_mask in candidate_side_masks
            if int(np.count_nonzero(candidate_mask & ~protected_extreme))
            >= EDGE_LUMINANCE_MIN_EDGE_PIXELS
        }
        if not valid_candidate_sides:
            return []

        generated_lab = cv2.cvtColor(generated_np, cv2.COLOR_RGB2LAB).astype(
            np.float32
        )
        original_lab = cv2.cvtColor(original_np, cv2.COLOR_RGB2LAB).astype(
            np.float32
        )
        side_stats: List[Dict[str, Any]] = []

        for side_name, inner_edge, outer_edge in side_masks:
            inner_eval = inner_edge & ~protected_extreme
            if (
                int(np.count_nonzero(inner_eval)) < EDGE_LUMINANCE_MIN_EDGE_PIXELS
            ):
                continue

            inner_l = generated_lab[:, :, 0][inner_eval]
            outer_l = original_lab[:, :, 0][inner_eval]
            if inner_l.size < EDGE_LUMINANCE_MIN_EDGE_PIXELS:
                continue

            score, values = self._edge_luminance_score_from_values(inner_l, outer_l)
            weight = max(
                EDGE_LUMINANCE_MIN_EDGE_PIXELS,
                int(inner_l.size),
            )
            side_stats.append(
                {
                    **values,
                    "side": side_name,
                    "score": score,
                    "weight": weight,
                    "inner_edge": inner_eval,
                    "outer_edge": inner_eval,
                }
            )

        return side_stats

    def _edge_luminance_eval_side_stats(
        self,
        generated_np: np.ndarray,
        original_np: np.ndarray,
        correction_mask: np.ndarray,
        all_inpaint_mask: Optional[np.ndarray] = None,
    ) -> List[Dict[str, Any]]:
        side_masks = self._rect_side_luminance_sample_masks(
            correction_mask, EDGE_LUMINANCE_EVAL_INSET
        )
        if not side_masks:
            return []

        protected_extreme = self._extreme_tone_mask(generated_np)
        candidate_side_masks = self._rect_side_luminance_sample_masks(
            correction_mask, EDGE_LUMINANCE_SAMPLE_INSET
        )
        valid_candidate_sides = {
            name
            for name, candidate_mask in candidate_side_masks
            if int(np.count_nonzero(candidate_mask & ~protected_extreme))
            >= EDGE_LUMINANCE_MIN_EDGE_PIXELS
        }
        if not valid_candidate_sides:
            return []

        generated_lab = cv2.cvtColor(generated_np, cv2.COLOR_RGB2LAB).astype(
            np.float32
        )
        original_lab = cv2.cvtColor(original_np, cv2.COLOR_RGB2LAB).astype(
            np.float32
        )

        mask = np.asarray(correction_mask).astype(bool)
        radius = max(0, int(EDGE_LUMINANCE_EVAL_RADIUS))
        generated_l = generated_lab[:, :, 0]
        original_l = original_lab[:, :, 0]
        side_stats: List[Dict[str, Any]] = []
        for side_name, sample_line in side_masks:
            if side_name not in valid_candidate_sides:
                continue
            eval_mask = sample_line & ~protected_extreme
            if int(np.count_nonzero(eval_mask)) < EDGE_LUMINANCE_MIN_EDGE_PIXELS:
                continue

            points_y, points_x = np.where(eval_mask)
            if points_y.size == 0 or points_x.size == 0:
                continue
            point_y = int(points_y[0])
            point_x = int(points_x[0])
            y1 = max(0, point_y - radius)
            y2 = min(mask.shape[0], point_y + radius + 1)
            x1 = max(0, point_x - radius)
            x2 = min(mask.shape[1], point_x + radius + 1)
            window_mask = np.zeros_like(mask)
            window_mask[y1:y2, x1:x2] = True
            window_mask &= mask
            window_mask &= ~protected_extreme
            if int(np.count_nonzero(window_mask)) < EDGE_LUMINANCE_MIN_EDGE_PIXELS:
                continue

            inner_l = generated_l[window_mask]
            outer_l = original_l[window_mask]
            if inner_l.size < EDGE_LUMINANCE_MIN_EDGE_PIXELS:
                continue

            score, values = self._edge_luminance_score_from_values(inner_l, outer_l)
            side_stats.append(
                {
                    **values,
                    "side": side_name,
                    "score": score,
                    "weight": int(inner_l.size),
                    "inner_edge": eval_mask,
                    "outer_edge": eval_mask,
                }
            )

        return side_stats

    def _edge_luminance_stats(
        self,
        generated_np: np.ndarray,
        original_np: np.ndarray,
        correction_mask: np.ndarray,
        all_inpaint_mask: Optional[np.ndarray] = None,
    ) -> Optional[Dict[str, Any]]:
        mask = np.asarray(correction_mask).astype(bool)
        if not np.any(mask):
            return None

        side_stats = self._edge_luminance_eval_side_stats(
            generated_np, original_np, mask, all_inpaint_mask
        )
        if not side_stats:
            return None

        total_weight = float(sum(int(stat["weight"]) for stat in side_stats))
        if total_weight <= 0:
            return None
        score = sum(float(stat["score"]) * int(stat["weight"]) for stat in side_stats)
        score /= total_weight

        def weighted_mean(key: str) -> float:
            return (
                sum(float(stat[key]) * int(stat["weight"]) for stat in side_stats)
                / total_weight
            )

        inner_edge = np.zeros_like(mask)
        outer_edge = np.zeros_like(mask)
        for stat in side_stats:
            inner_edge |= np.asarray(stat["inner_edge"]).astype(bool)
            outer_edge |= np.asarray(stat["outer_edge"]).astype(bool)

        return {
            "score": float(score),
            "inner_mean": weighted_mean("inner_mean"),
            "outer_mean": weighted_mean("outer_mean"),
            "inner_median": weighted_mean("inner_median"),
            "outer_median": weighted_mean("outer_median"),
            "inner_std": weighted_mean("inner_std"),
            "outer_std": weighted_mean("outer_std"),
            "inner_edge": inner_edge,
            "outer_edge": outer_edge,
            "side_stats": side_stats,
        }

    @staticmethod
    def _trimmed_luminance_mean(values: np.ndarray) -> float:
        values = np.asarray(values, dtype=np.float32)
        if values.size == 0:
            return 127.5
        trim = float(EDGE_LUMINANCE_INSIDE_TRIM_PERCENT)
        if values.size >= 10 and trim > 0:
            low, high = np.percentile(values, [trim, 100.0 - trim])
            trimmed = values[(values >= low) & (values <= high)]
            if trimmed.size > 0:
                values = trimmed
        return float(np.mean(values))

    @staticmethod
    def _rect_luminance_outer_band_mask(
        correction_mask: np.ndarray,
        band_width: int,
    ) -> np.ndarray:
        mask = np.asarray(correction_mask).astype(bool)
        outer = np.zeros_like(mask)
        if not np.any(mask):
            return outer

        ys, xs = np.where(mask)
        if ys.size == 0 or xs.size == 0:
            return outer
        x1 = int(xs.min())
        x2 = int(xs.max()) + 1
        y1 = int(ys.min())
        y2 = int(ys.max()) + 1
        h, w = mask.shape
        band_width = max(1, int(band_width))

        outer[max(0, y1 - band_width) : y1, x1:x2] = True
        outer[y2 : min(h, y2 + band_width), x1:x2] = True
        outer[y1:y2, max(0, x1 - band_width) : x1] = True
        outer[y1:y2, x2 : min(w, x2 + band_width)] = True
        outer &= ~mask
        return outer

    def _inside_luminance_stats(
        self,
        generated_np: np.ndarray,
        original_np: np.ndarray,
        correction_mask: np.ndarray,
    ) -> Optional[Dict[str, Any]]:
        mask = np.asarray(correction_mask).astype(bool)
        if not np.any(mask):
            return None

        generated_lab = cv2.cvtColor(generated_np, cv2.COLOR_RGB2LAB).astype(
            np.float32
        )
        original_lab = cv2.cvtColor(original_np, cv2.COLOR_RGB2LAB).astype(
            np.float32
        )
        generated_l_full = generated_lab[:, :, 0]
        original_l_full = original_lab[:, :, 0]

        protected = self._extreme_tone_mask(generated_np) | self._extreme_tone_mask(
            original_np
        )
        base_mask = mask & ~protected
        base_pixels = int(np.count_nonzero(base_mask))
        if base_pixels < EDGE_LUMINANCE_INSIDE_MIN_PIXELS:
            return None

        valid_mask = base_mask.copy()
        original_values = original_l_full[base_mask]
        generated_values = generated_l_full[base_mask]
        if original_values.size >= 10:
            original_low, original_high = np.percentile(original_values, [20, 80])
            generated_low, generated_high = np.percentile(generated_values, [20, 80])
            valid_mask &= original_l_full >= float(original_low)
            valid_mask &= original_l_full <= float(original_high)
            valid_mask &= generated_l_full >= float(generated_low)
            valid_mask &= generated_l_full <= float(generated_high)

        valid_mask &= (
            np.abs(original_l_full - generated_l_full)
            <= EDGE_LUMINANCE_INSIDE_MAX_SOURCE_DIFF
        )

        outer_band = self._rect_luminance_outer_band_mask(
            mask, EDGE_LUMINANCE_INSIDE_BOUNDARY_BAND
        )
        outer_band &= ~protected
        if int(np.count_nonzero(outer_band)) >= EDGE_LUMINANCE_INSIDE_MIN_PIXELS:
            boundary_l = original_l_full[outer_band]
            boundary_mean = self._trimmed_luminance_mean(boundary_l)
            valid_mask &= (
                np.abs(original_l_full - boundary_mean)
                <= EDGE_LUMINANCE_INSIDE_BOUNDARY_TOLERANCE
            ) | (
                np.abs(generated_l_full - boundary_mean)
                <= EDGE_LUMINANCE_INSIDE_BOUNDARY_TOLERANCE
            )

        min_valid_pixels = max(
            EDGE_LUMINANCE_INSIDE_MIN_PIXELS,
            int(round(base_pixels * EDGE_LUMINANCE_INSIDE_MIN_VALID_RATIO)),
        )
        if int(np.count_nonzero(valid_mask)) < min_valid_pixels:
            return None

        generated_l = generated_lab[:, :, 0][valid_mask]
        original_l = original_lab[:, :, 0][valid_mask]
        if generated_l.size < min_valid_pixels:
            return None

        generated_mean = float(np.mean(generated_l))
        original_mean = float(np.mean(original_l))
        generated_median = float(np.median(generated_l))
        original_median = float(np.median(original_l))
        generated_trimmed = self._trimmed_luminance_mean(generated_l)
        original_trimmed = self._trimmed_luminance_mean(original_l)

        mean_delta = original_mean - generated_mean
        median_delta = original_median - generated_median
        trimmed_delta = original_trimmed - generated_trimmed
        mean_score = abs(mean_delta)
        median_score = abs(median_delta)
        trimmed_score = abs(trimmed_delta)
        score = (
            0.50 * trimmed_score
            + 0.30 * median_score
            + 0.20 * mean_score
        )

        return {
            "score": float(score),
            "mean_score": float(mean_score),
            "median_score": float(median_score),
            "trimmed_score": float(trimmed_score),
            "mean_delta": float(mean_delta),
            "median_delta": float(median_delta),
            "trimmed_delta": float(trimmed_delta),
            "inner_mean": generated_mean,
            "outer_mean": original_mean,
            "inner_median": generated_median,
            "outer_median": original_median,
            "inner_trimmed_mean": generated_trimmed,
            "outer_trimmed_mean": original_trimmed,
            "weight": int(generated_l.size),
            "valid_mask": valid_mask,
            "valid_ratio": float(generated_l.size / max(base_pixels, 1)),
        }

    @staticmethod
    def _luminance_selection_score(
        edge_score: Optional[float],
        inside_score: Optional[float],
    ) -> float:
        score = 0.0
        has_score = False
        if edge_score is not None and np.isfinite(edge_score):
            score += float(edge_score)
            has_score = True
        if inside_score is not None and np.isfinite(inside_score):
            score += EDGE_LUMINANCE_INSIDE_SCORE_WEIGHT * float(inside_score)
            has_score = True
        return score if has_score else float("inf")

    def _build_luminance_candidate(
        self,
        generated_np: np.ndarray,
        original_np: np.ndarray,
        correction_mask: np.ndarray,
        stats: Dict[str, Any],
        mode: str,
    ) -> Optional[np.ndarray]:
        mask = np.asarray(correction_mask).astype(bool)
        target_mask = mask & ~self._extreme_tone_mask(generated_np)
        if int(np.count_nonzero(target_mask)) < EDGE_LUMINANCE_MIN_EDGE_PIXELS:
            return None

        lab = cv2.cvtColor(generated_np, cv2.COLOR_RGB2LAB).astype(np.float32)
        l_channel = lab[:, :, 0]
        target_l = l_channel[target_mask].astype(np.float32)

        inner_mean = float(stats["inner_mean"])
        outer_mean = float(stats["outer_mean"])
        inner_median = float(stats["inner_median"])
        outer_median = float(stats["outer_median"])
        inner_std = max(float(stats.get("inner_std", 1.0)), 1e-6)
        outer_std = max(float(stats.get("outer_std", 1.0)), 1e-6)

        if mode == "median_shift":
            delta = float(stats.get("median_delta", outer_median - inner_median))
        elif mode in {"mean_shift", "inside_shift"}:
            delta = float(stats.get("mean_delta", outer_mean - inner_mean))
        elif mode == "mask_mean_shift":
            delta = float(stats.get("mean_delta", outer_mean - inner_mean))
        elif mode == "mask_median_shift":
            delta = float(stats.get("median_delta", outer_median - inner_median))
        elif mode == "mask_trimmed_mean_shift":
            delta = float(
                stats.get(
                    "trimmed_delta",
                    stats.get("mean_delta", outer_mean - inner_mean),
                )
            )
        else:
            return None
        corrected_l = target_l + np.clip(delta, -48.0, 48.0)

        l_channel[target_mask] = np.clip(corrected_l, 0, 255)

        converted_np = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
        result_np = generated_np.copy()
        result_np[target_mask] = converted_np[target_mask]
        return result_np

    def _match_luminance_edge_guarded_np(
        self,
        generated_np: np.ndarray,
        original_np: np.ndarray,
        correction_mask: np.ndarray,
        all_inpaint_mask: Optional[np.ndarray] = None,
        verbose: bool = False,
        label: str = "region",
    ) -> Tuple[np.ndarray, bool]:
        return self._match_luminance_rect_side_guarded_np(
            generated_np,
            original_np,
            correction_mask,
            all_inpaint_mask,
            verbose=verbose,
            label=label,
        )

        mask = np.asarray(correction_mask).astype(bool)
        if not np.any(mask):
            return generated_np, False

        stats = self._edge_luminance_stats(
            generated_np, original_np, mask, all_inpaint_mask
        )
        if stats is None:
            log_message(
                f"  - Luminance edge check skipped for {label}: not enough usable edge pixels",
                verbose=verbose,
            )
            return generated_np, False

        base_score = float(stats["score"])
        if base_score <= EDGE_LUMINANCE_TRIGGER_DELTA:
            log_message(
                f"  - Luminance edge check for {label}: ΔL={base_score:.1f}, keeping Flux",
                verbose=verbose,
            )
            return generated_np, False

        candidates = []
        for mode in ("median_shift", "mean_shift", "affine", "soft_affine"):
            candidate_np = self._build_luminance_candidate(
                generated_np, original_np, mask, stats, mode
            )
            if candidate_np is None:
                continue
            candidate_stats = self._edge_luminance_stats(
                candidate_np, original_np, mask, all_inpaint_mask
            )
            if candidate_stats is None:
                continue
            candidates.append((float(candidate_stats["score"]), mode, candidate_np))

        if not candidates:
            log_message(
                f"  - Luminance correction skipped for {label}: no valid candidate",
                verbose=verbose,
            )
            return generated_np, False

        best_score, best_mode, best_np = min(candidates, key=lambda item: item[0])
        improvement = base_score - best_score
        improvement_ratio = improvement / max(base_score, 1e-6)

        if (
            improvement < EDGE_LUMINANCE_MIN_IMPROVEMENT
            or best_score > EDGE_LUMINANCE_ACCEPT_DELTA
            or (
                best_score > EDGE_LUMINANCE_TARGET_DELTA
                and improvement_ratio < 0.35
            )
        ):
            log_message(
                "  - Luminance correction rejected for "
                f"{label}: best {best_mode} ΔL={best_score:.1f}, "
                f"Flux ΔL={base_score:.1f}",
                verbose=verbose,
            )
            return generated_np, False

        candidate_summary = ", ".join(
            f"{mode}:{score:.1f}" for score, mode, _ in sorted(candidates)
        )
        log_message(
            "  - Luminance correction selected for "
            f"{label}: {best_mode} ΔL {base_score:.1f}->{best_score:.1f} "
            f"({candidate_summary})",
            verbose=verbose,
        )
        return best_np, True

    def _match_luminance_rect_side_guarded_np(
        self,
        generated_np: np.ndarray,
        original_np: np.ndarray,
        correction_mask: np.ndarray,
        all_inpaint_mask: Optional[np.ndarray] = None,
        verbose: bool = False,
        label: str = "region",
    ) -> Tuple[np.ndarray, bool]:
        mask = np.asarray(correction_mask).astype(bool)
        if not np.any(mask):
            return generated_np, False

        edge_stats = self._edge_luminance_stats(
            generated_np, original_np, mask, all_inpaint_mask
        )
        inside_stats = self._inside_luminance_stats(
            generated_np, original_np, mask
        )
        if edge_stats is None and inside_stats is None:
            log_message(
                f"  - Luminance rect-side check skipped for {label}: "
                "not enough usable pixels",
                verbose=verbose,
            )
            return generated_np, False

        base_edge_score = (
            float(edge_stats["score"]) if edge_stats is not None else None
        )
        base_inside_score = (
            float(inside_stats["score"]) if inside_stats is not None else None
        )
        edge_clear = (
            base_edge_score is None
            or base_edge_score <= EDGE_LUMINANCE_TRIGGER_DELTA
        )
        inside_clear = (
            base_inside_score is None
            or base_inside_score <= EDGE_LUMINANCE_TRIGGER_DELTA
        )
        if edge_clear and inside_clear:
            edge_text = (
                f"{base_edge_score:.1f}" if base_edge_score is not None else "n/a"
            )
            inside_text = (
                f"{base_inside_score:.1f}"
                if base_inside_score is not None
                else "n/a"
            )
            log_message(
                f"  - Luminance rect-side check for {label}: "
                f"edge dL={edge_text}, inside dL={inside_text}, keeping Flux",
                verbose=verbose,
            )
            return generated_np, False

        base_score = self._luminance_selection_score(
            base_edge_score, base_inside_score
        )

        side_stats = self._edge_luminance_side_stats(
            generated_np, original_np, mask, all_inpaint_mask
        )
        if not side_stats and inside_stats is None:
            log_message(
                f"  - Luminance correction skipped for {label}: "
                "no valid candidate source",
                verbose=verbose,
            )
            return generated_np, False

        candidates = []

        def add_candidate(candidate_np: Optional[np.ndarray], mode_name: str) -> None:
            if candidate_np is None:
                return
            candidate_edge_stats = self._edge_luminance_stats(
                candidate_np, original_np, mask, all_inpaint_mask
            )
            candidate_inside_stats = self._inside_luminance_stats(
                candidate_np, original_np, mask
            )
            candidate_edge_score = (
                float(candidate_edge_stats["score"])
                if candidate_edge_stats is not None
                else None
            )
            candidate_inside_score = (
                float(candidate_inside_stats["score"])
                if candidate_inside_stats is not None
                else None
            )
            if (
                base_inside_score is not None
                and candidate_inside_score is not None
                and candidate_inside_score
                > base_inside_score + EDGE_LUMINANCE_INSIDE_WORSEN_TOLERANCE
            ):
                return
            if (
                base_edge_score is not None
                and candidate_edge_score is not None
                and candidate_edge_score
                > base_edge_score + EDGE_LUMINANCE_INSIDE_WORSEN_TOLERANCE
            ):
                return
            candidate_score = self._luminance_selection_score(
                candidate_edge_score, candidate_inside_score
            )
            if not np.isfinite(candidate_score):
                return
            candidates.append(
                (
                    float(candidate_score),
                    float(
                        candidate_edge_score
                        if candidate_edge_score is not None
                        else candidate_score
                    ),
                    float(
                        candidate_inside_score
                        if candidate_inside_score is not None
                        else candidate_score
                    ),
                    mode_name,
                    candidate_np,
                )
            )

        for side_stat in side_stats:
            side_name = str(side_stat.get("side", "side"))
            candidate_np = self._build_luminance_candidate(
                generated_np, original_np, mask, side_stat, "inside_shift"
            )
            add_candidate(candidate_np, f"{side_name}/inside_shift")

        if inside_stats is not None:
            for mode in (
                "mask_trimmed_mean_shift",
                "mask_mean_shift",
                "mask_median_shift",
            ):
                candidate_np = self._build_luminance_candidate(
                    generated_np, original_np, mask, inside_stats, mode
                )
                add_candidate(candidate_np, mode)

        if not candidates:
            log_message(
                f"  - Luminance correction skipped for {label}: no valid candidate",
                verbose=verbose,
            )
            return generated_np, False

        best_score, best_edge_score, best_inside_score, best_mode, best_np = min(
            candidates, key=lambda item: (item[0], item[2], item[1])
        )
        improvement = base_score - best_score
        if improvement <= EDGE_LUMINANCE_MIN_IMPROVEMENT:
            edge_text = (
                f"{base_edge_score:.1f}" if base_edge_score is not None else "n/a"
            )
            inside_text = (
                f"{base_inside_score:.1f}"
                if base_inside_score is not None
                else "n/a"
            )
            log_message(
                "  - Luminance correction rejected for "
                f"{label}: best {best_mode} score={best_score:.1f}, "
                f"Flux score={base_score:.1f} "
                f"(edge {edge_text}->{best_edge_score:.1f}, "
                f"inside {inside_text}->{best_inside_score:.1f})",
                verbose=verbose,
            )
            return generated_np, False

        candidate_summary = ", ".join(
            f"{mode}:s{score:.1f}/e{edge:.1f}/i{inside:.1f}"
            for score, edge, inside, mode, _ in sorted(candidates)[:8]
        )
        if len(candidates) > 8:
            candidate_summary += f", ... total={len(candidates)}"
        edge_text = (
            f"{base_edge_score:.1f}" if base_edge_score is not None else "n/a"
        )
        inside_text = (
            f"{base_inside_score:.1f}"
            if base_inside_score is not None
            else "n/a"
        )
        log_message(
            "  - Luminance correction selected for "
            f"{label}: {best_mode} score {base_score:.1f}->{best_score:.1f} "
            f"(edge {edge_text}->{best_edge_score:.1f}, "
            f"inside {inside_text}->{best_inside_score:.1f}) "
            f"({candidate_summary})",
            verbose=verbose,
        )
        return best_np, True

    def _match_luminance(
        self,
        generated_pil: Image.Image,
        original_crop_pil: Image.Image,
        mask_crop_np: np.ndarray,
        verbose: bool = False,
    ) -> Image.Image:
        """Match local tone and chroma with the Local boundary color field."""
        if not np.any(mask_crop_np):
            return generated_pil

        original_np = np.asarray(original_crop_pil.convert("RGB"))
        generated_np = np.asarray(generated_pil.convert("RGB")).copy()
        from core.image.luminance import local_boundary_color_field
        corrected_np = local_boundary_color_field(generated_np, original_np, mask_crop_np)
        log_message("  - Local boundary color field correction", verbose=verbose)
        return Image.fromarray(corrected_np)

    def _match_luminance_per_region(
        self,
        generated_pil: Image.Image,
        original_crop_pil: Image.Image,
        grouped_mask_crop_np: np.ndarray,
        region_mask_crops: List[np.ndarray],
        verbose: bool = False,
    ) -> Image.Image:
        """Apply Local boundary color field independently to grouped regions."""
        if not region_mask_crops or not np.any(grouped_mask_crop_np):
            return generated_pil

        original_np = np.asarray(original_crop_pil.convert("RGB"))
        generated_np = np.asarray(generated_pil.convert("RGB")).copy()
        from core.image.luminance import local_boundary_color_field
        corrected_np = local_boundary_color_field(
            generated_np, original_np, grouped_mask_crop_np, region_mask_crops,
        )
        log_message(
            f"  - Local boundary color field: {len(region_mask_crops)} grouped region(s)",
            verbose=verbose,
        )
        return Image.fromarray(corrected_np)

    def _prepare_image_for_inference(
        self,
        image_pil: Image.Image,
        verbose: bool = False,
        fit_narrow_crops: bool = False,
    ) -> Tuple[Image.Image, int, int]:
        """Prepare image for Klein inference.

        Optionally scales the image to approximately 1 megapixel while maintaining
        aspect ratio. When that scaling is disabled, large crops are still capped
        to 4MP. Dimensions are always kept within model constraints.

        Args:
            image_pil: Input PIL image
            verbose: Whether to print verbose output
            fit_narrow_crops: Enlarge only an invalid short side for mode 3's
                panel-bounded crops, independently of optional 1MP upscaling.

        Returns:
            Tuple of (prepared image, original width, original height)
        """
        orig_w, orig_h = image_pil.size
        current_pixels = orig_w * orig_h

        if current_pixels <= 0:
            scale = 1.0
            reason = "model-compatible dimensions"
        elif self.upscale_small_crops:
            target_pixels = 1_048_576  # 2^20 = 1024x1024
            scale = math.sqrt(target_pixels / current_pixels)
            reason = "~1MP, multiples of 16"
        elif current_pixels > self.MAX_INFERENCE_PIXELS:
            scale = math.sqrt(self.MAX_INFERENCE_PIXELS / current_pixels)
            reason = "4MP cap, multiples of 16"
        else:
            scale = 1.0
            reason = "model-compatible dimensions"

        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)

        new_w = self._quantize_dimension(new_w)
        new_h = self._quantize_dimension(new_h)
        # Panel-bounded crops can be long strips. Resize the exact crop's short
        # side to satisfy Flux2's input check without sampling adjacent panels.
        if fit_narrow_crops:
            minimum_short_side = math.ceil(
                max(new_w, new_h) / self.MAX_INFERENCE_ASPECT_RATIO / self.RESOLUTION_MULTIPLE
            ) * self.RESOLUTION_MULTIPLE
            if new_w < minimum_short_side:
                new_w = minimum_short_side
                reason += ", narrow crop upscaling to fit 8:1"
            if new_h < minimum_short_side:
                new_h = minimum_short_side
                reason += ", narrow crop upscaling to fit 8:1"
        while new_w * new_h > self.MAX_INFERENCE_PIXELS:
            if new_w >= new_h and new_w > self.MIN_RESOLUTION:
                new_w -= self.RESOLUTION_MULTIPLE
            elif new_h > self.MIN_RESOLUTION:
                new_h -= self.RESOLUTION_MULTIPLE
            else:
                break

        if (new_w, new_h) != (orig_w, orig_h):
            log_message(
                f"  - Scaling {orig_w}x{orig_h} -> {new_w}x{new_h} ({reason})",
                verbose=verbose,
            )
            image_pil = image_pil.resize((new_w, new_h), Image.Resampling.LANCZOS)

        return image_pil, orig_w, orig_h

    def inpaint_mask(
        self,
        image_pil: Image.Image,
        mask_np: np.ndarray,
        seed: int = 1,
        verbose: bool = False,
        strict_mask_clipping: bool = False,
        composite_clip_bbox: Optional[Tuple[int, int, int, int]] = None,
        ocr_params: Optional[Dict] = None,
        luminance_match_masks: Optional[List[np.ndarray]] = None,
        context_panels: Optional[List[Tuple[int, int, int, int]]] = None,
        context_panel_bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> Image.Image:
        """Inpaint a specific mask region in the image using Flux.2 Klein.

        Args:
            image_pil: PIL Image to inpaint
            mask_np: Numpy mask array (H, W) with True for areas to inpaint
            seed: Random seed for inference
            verbose: Whether to print verbose output
            strict_mask_clipping: When True, ensure compositing is limited to the
                original mask extent
            composite_clip_bbox: Optional (x1, y1, x2, y2) bbox to clip the final
                composite mask to
            ocr_params: Optional OCR parameters dict for cache key generation
            luminance_match_masks: Optional original region masks to use for
                independent luminance matching inside a grouped Flux crop
            context_panels: When supplied, keep native context within its panel
                or avoid adding other panels around unmatched text.
            context_panel_bbox: Smallest panel containing the replacement box.

        Returns:
            PIL.Image: The inpainted image
        """
        from scipy.ndimage import distance_transform_edt

        mask_np = np.asarray(mask_np)
        if mask_np.dtype != bool:
            mask_np = mask_np.astype(bool)

        if not np.any(mask_np):
            return image_pil

        generator_seed, random_seed_requested = _resolve_flux_seed(seed)
        cache_seed = -1 if random_seed_requested else generator_seed
        if random_seed_requested:
            log_message(
                f"  - Random Flux seed selected: {generator_seed}",
                verbose=verbose or self.verbose,
            )

        log_message(
            f"  - Flux.2 Klein {self.variant.upper()} inpainting...", verbose=verbose
        )

        ys, xs = np.where(mask_np)
        if len(ys) == 0 or len(xs) == 0:
            return image_pil

        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())
        bbox_width = x_max - x_min
        bbox_height = y_max - y_min

        # Calculate context padding (doubled for Klein vs Kontext)
        padding_pixels = int(max(bbox_width, bbox_height) * CONTEXT_PADDING_RATIO)
        padding = int(
            min(padding_pixels, MAX_CONTEXT_PADDING) * self.KLEIN_PADDING_MULTIPLIER
        )

        blur_radius = int(max(bbox_width, bbox_height) * BLUR_SCALE_FACTOR)
        blur_radius = max(MIN_BLUR_RADIUS, min(blur_radius, MAX_BLUR_RADIUS))

        img_h, img_w = mask_np.shape
        crop_metadata = {}
        if context_panels is not None:
            from core.osb_cleanup import panel_context_crop
            planning_bbox = (x_min, y_min, x_max + 1, y_max + 1)
            x1, y1, x2, y2 = panel_context_crop(planning_bbox, img_w, img_h, padding,
                                              context_panels, context_panel_bbox)
            # Model dimensions are handled by resizing this exact native crop.
            # Minimum-size expansion and rounding must not sample another panel.
            crop_metadata = dict(context_policy="panel_batch_v3", planning_bbox=planning_bbox,
                                 panel_bbox=context_panel_bbox, requested_padding=padding,
                                 context_panels=context_panels, narrow_crop_upscale="aspect_fit_v1")
        else:
            x1 = max(0, x_min - padding)
            y1 = max(0, y_min - padding)
            x2 = min(img_w, x_max + 1 + padding)
            y2 = min(img_h, y_max + 1 + padding)
            x1, y1, x2, y2 = self._expand_bounds_to_min_size(x1, y1, x2, y2, img_w, img_h)

            width = min(self._quantize_dimension(x2 - x1), img_w)
            height = min(self._quantize_dimension(y2 - y1), img_h)

            if x1 + width > img_w:
                x1 = max(0, img_w - width)
            if y1 + height > img_h:
                y1 = max(0, img_h - height)
            x2 = x1 + width
            y2 = y1 + height
        width = x2 - x1
        height = y2 - y1

        if width <= 0 or height <= 0:
            log_message(
                f"  - Region has invalid size ({width}x{height}), skipping",
                verbose=verbose,
            )
            return image_pil

        log_message(
            f"  - Processing region at ({x1}, {y1}) size {width}x{height}",
            verbose=verbose,
        )

        image_cropped_pil = image_pil.crop((x1, y1, x2, y2))
        mask_crop_np = mask_np[y1:y2, x1:x2]

        # Build cache parameters
        cache_params = {
            "cache_version": "osb-rect-raw-v14-filtered-inside-luminance",
            "bbox": (x1, y1, width, height),
            "padding": padding,
            "blur": blur_radius,
            "variant": self.variant,
            "lum_corr": self.luminance_correction,
            "upscale_small": self.upscale_small_crops,
            "max_pixels": self.MAX_INFERENCE_PIXELS,
            "min_size": (self.MIN_RESOLUTION, self.MIN_RESOLUTION),
        }
        cache_params.update(crop_metadata)
        local_luminance_masks: List[np.ndarray] = []
        if luminance_match_masks:
            lum_region_signature = []
            for region_mask in luminance_match_masks:
                region_mask_np = np.asarray(region_mask)
                if region_mask_np.dtype != bool:
                    region_mask_np = region_mask_np.astype(bool)
                if region_mask_np.shape == mask_np.shape:
                    region_crop = region_mask_np[y1:y2, x1:x2]
                elif region_mask_np.shape == mask_crop_np.shape:
                    region_crop = region_mask_np
                else:
                    continue
                if not np.any(region_crop):
                    continue
                local_luminance_masks.append(region_crop)
                local_bbox = self._local_mask_signature_bbox(region_crop)
                lum_region_signature.append(
                    (local_bbox, int(np.count_nonzero(region_crop)))
                )
            if lum_region_signature:
                cache_params["lum_regions"] = tuple(lum_region_signature)
        if strict_mask_clipping:
            cache_params["strict_clip"] = True
        if composite_clip_bbox is not None:
            cache_params["clip_bbox"] = tuple(composite_clip_bbox)
        if ocr_params:
            cache_params.update(ocr_params)

        cache_key = None
        cached_patch = None
        if self.cache.should_use_inpaint_cache(cache_seed) and not (
            (self.quality_retry is not None and self.quality_retry.enabled)
            or (self.quality_repair is not None and self.quality_repair.enabled)
        ):
            # Downsample mask signature to reduce sensitivity to minor jitter
            if mask_crop_np.size > 0:
                sig_h = min(64, max(4, mask_crop_np.shape[0]))
                sig_w = min(64, max(4, mask_crop_np.shape[1]))
                mask_sig = (
                    torch.from_numpy(mask_crop_np.astype(np.float32))
                    .unsqueeze(0)
                    .unsqueeze(0)
                )
                mask_sig = torch.nn.functional.interpolate(
                    mask_sig, size=(sig_h, sig_w), mode="bilinear", align_corners=False
                )
                mask_sig_np = (mask_sig > 0.5).cpu().numpy().astype(np.uint8)[0, 0]
            else:
                mask_sig_np = mask_crop_np

            cache_key = self.cache.get_inpaint_cache_key(
                image_cropped_pil,
                mask_sig_np,
                cache_seed,
                self.num_inference_steps,
                0.0,  # Klein doesn't use residual_diff_threshold
                self.KLEIN_GUIDANCE_SCALE,
                self.prompt,
                cache_params,
            )
            cached_patch = self.cache.get_inpainted_image(cache_key)
            if cached_patch is not None:
                log_message("  - Using cached inpainting patch", verbose=verbose)

        mask_float = mask_crop_np.astype(np.float32)
        if blur_radius > 0:
            d_out = distance_transform_edt(~mask_crop_np)
            d_in = distance_transform_edt(mask_crop_np)
            alpha = np.zeros_like(d_out, np.float32)
            alpha[d_in > 0] = 1.0
            ramp = np.clip(1.0 - (d_out / blur_radius), 0.0, 1.0)
            alpha[d_out > 0] = ramp[d_out > 0]
            mask_for_composite = torch.from_numpy(alpha)[None, ...]
        else:
            mask_for_composite = torch.from_numpy(mask_float)[None, ...]

        if strict_mask_clipping:
            original_mask_crop = torch.from_numpy(mask_crop_np.astype(np.float32))
            mask_for_composite = mask_for_composite * original_mask_crop

        if composite_clip_bbox is not None:
            clip_x1, clip_y1, clip_x2, clip_y2 = composite_clip_bbox
            clip_x1 = max(0, min(img_w, clip_x1))
            clip_x2 = max(0, min(img_w, clip_x2))
            clip_y1 = max(0, min(img_h, clip_y1))
            clip_y2 = max(0, min(img_h, clip_y2))

            start_x = max(0, clip_x1 - x1)
            end_x = min(width, clip_x2 - x1)
            start_y = max(0, clip_y1 - y1)
            end_y = min(height, clip_y2 - y1)

            if end_x <= start_x or end_y <= start_y:
                mask_for_composite = torch.zeros_like(mask_for_composite)
            else:
                clipped_mask = torch.zeros_like(mask_for_composite)
                clipped_mask[:, start_y:end_y, start_x:end_x] = mask_for_composite[
                    :, start_y:end_y, start_x:end_x
                ]
                mask_for_composite = clipped_mask

        patch_pil = cached_patch
        repaired_patch = False

        if patch_pil is None:
            inference_image, _, _ = self._prepare_image_for_inference(
                image_cropped_pil,
                verbose=verbose,
                fit_narrow_crops=context_panels is not None,
            )
            inference_w, inference_h = inference_image.size

            if inference_image.mode == "RGBA":
                inference_image = inference_image.convert("RGB")

            self.load_models()

            if self.pipeline is None:
                log_message(
                    f"Warning: Flux Klein {self.variant.upper()} pipeline unavailable.",
                    always_print=True,
                )
                return image_pil

            log_message("  - Running inference...", verbose=verbose)

            patch_pil, diagnostic_id, repaired_patch = self._generate_klein_patch(
                inference_image, mask_for_composite, (x1, y1, x2, y2),
                generator_seed, (width, height), verbose, source_crop=image_cropped_pil,
                **(dict(crop_metadata=crop_metadata) if crop_metadata else {}))

        else:
            diagnostic_id = _capture_flux_input(
                f"Flux Klein {self.variant}", image_cropped_pil, mask_for_composite,
                (x1, y1, x2, y2), generator_seed, cached=True,
                **crop_metadata,
            )
            _capture_flux_output(diagnostic_id, cached_patch, cached=True)

        uncorrected_patch_pil = patch_pil
        if self.luminance_correction and not repaired_patch:
            if local_luminance_masks:
                patch_pil = self._match_luminance_per_region(
                    generated_pil=patch_pil,
                    original_crop_pil=image_cropped_pil,
                    grouped_mask_crop_np=mask_crop_np,
                    region_mask_crops=local_luminance_masks,
                    verbose=verbose,
                )
            else:
                patch_pil = self._match_luminance(
                    generated_pil=patch_pil,
                    original_crop_pil=image_cropped_pil,
                    mask_crop_np=mask_crop_np,
                    verbose=verbose,
                )

        dest_tensor = torch.from_numpy(
            np.asarray(image_pil, dtype=np.float32) / 255.0
        ).unsqueeze(0)
        src_tensor = torch.from_numpy(
            np.asarray(patch_pil, dtype=np.float32) / 255.0
        ).unsqueeze(0)

        # Fix channel mismatch (e.g. RGBA destination vs RGB source)
        dest_channels = dest_tensor.shape[-1]
        src_channels = src_tensor.shape[-1]

        if dest_channels > src_channels:
            padding = torch.ones(
                (*src_tensor.shape[:-1], dest_channels - src_channels),
                device=src_tensor.device,
                dtype=src_tensor.dtype,
            )
            src_tensor = torch.cat([src_tensor, padding], dim=-1)
        elif src_channels > dest_channels:
            src_tensor = src_tensor[..., :dest_channels]

        # Use FluxKontextInpainter's composite method (same logic)
        dest_tensor = dest_tensor.movedim(-1, 1)
        src_tensor = src_tensor.movedim(-1, 1)

        mask_interp = torch.nn.functional.interpolate(
            mask_for_composite.reshape(
                (-1, 1, mask_for_composite.shape[-2], mask_for_composite.shape[-1])
            ),
            size=(src_tensor.shape[2], src_tensor.shape[3]),
            mode="bilinear",
        )

        composited = dest_tensor.clone()
        visible_h = min(src_tensor.shape[2], dest_tensor.shape[2] - y1)
        visible_w = min(src_tensor.shape[3], dest_tensor.shape[3] - x1)

        if visible_h > 0 and visible_w > 0:
            src_portion = src_tensor[:, :, :visible_h, :visible_w]
            mask_portion = mask_interp[:, :, :visible_h, :visible_w]
            dest_portion = composited[:, :, y1 : y1 + visible_h, x1 : x1 + visible_w]

            blended = src_portion * mask_portion + dest_portion * (1 - mask_portion)
            composited[:, :, y1 : y1 + visible_h, x1 : x1 + visible_w] = blended

        composited = composited.movedim(1, -1)
        composited_pil = Image.fromarray(
            (composited[0].cpu().numpy() * 255).astype("uint8")
        )

        # Save to cache if generated (not from cache)
        if (
            self.cache.should_use_inpaint_cache(cache_seed)
            and cache_key is not None
            and cached_patch is None
        ):
            self.cache.set_inpainted_image(cache_key, uncorrected_patch_pil)

        if inspection_enabled():
            emit_inspection("klein_luminance_raw", image=uncorrected_patch_pil,
                            bbox=(x1, y1, x2, y2), alpha=mask_for_composite.cpu().numpy().squeeze(0))
            emit_inspection("klein_corrected", request_id=diagnostic_id, image=patch_pil)
        return composited_pil


class LamaMangaInpainter:
    """Anime/manga-finetuned Big-LaMa inpainter."""

    MODEL_URL = (
        "https://github.com/Sanster/models/releases/download/"
        "AnimeMangaInpainting/anime-manga-big-lama.pt"
    )

    PAD_MOD = 8

    def __init__(
        self,
        device: Optional[torch.device] = None,
        model_path: Optional[str] = None,
        verbose: bool = False,
    ):
        self.DEVICE = device if device is not None else get_best_device()
        self.verbose = verbose

        if model_path:
            self.model_path = Path(model_path)
        else:
            self.model_path = (
                Path(__file__).resolve().parents[2]
                / "models" / "inpainting"
                / "anime-manga-big-lama.pt"
            )

        self.model = None

    def _ensure_model(self) -> Path:
        """Download the TorchScript checkpoint on first use."""
        if self.model_path.exists():
            return self.model_path

        self.model_path.parent.mkdir(parents=True, exist_ok=True)

        log_message(
            "Preparing manga-finetuned LaMa model...",
            always_print=True,
        )

        # Reuse checkpoints from the initial integration, keeping this install portable.
        legacy_path = Path(torch.hub.get_dir()) / "checkpoints" / self.model_path.name
        temporary_path = self.model_path.with_suffix(".download")
        try:
            if legacy_path.is_file():
                shutil.copyfile(legacy_path, temporary_path)
            else:
                torch.hub.download_url_to_file(
                    self.MODEL_URL, str(temporary_path), progress=True,
                )
            temporary_path.replace(self.model_path)
        finally:
            temporary_path.unlink(missing_ok=True)

        return self.model_path

    def load_models(self):
        if self.model is not None:
            return

        model_path = self._ensure_model()

        log_message(
            f"Loading LaMa Manga on {self.DEVICE}...",
            always_print=True,
        )

        # TorchScript's Windows filename loader cannot open some Unicode paths.
        # Python can open the file safely and pass its contents to TorchScript.
        with model_path.open("rb") as checkpoint:
            self.model = torch.jit.load(
                checkpoint, map_location=self.DEVICE,
            ).eval()

    def unload_models(self):
        self.model = None
        empty_cache(self.DEVICE)

    @staticmethod
    def _pad_to_mod(
        image_tensor: torch.Tensor,
        mask_tensor: torch.Tensor,
        mod: int = 8,
    ):
        """Pad H/W to multiples of 8, as required by LaMa."""
        height = image_tensor.shape[-2]
        width = image_tensor.shape[-1]

        pad_h = (-height) % mod
        pad_w = (-width) % mod

        if pad_h == 0 and pad_w == 0:
            return image_tensor, mask_tensor, height, width

        image_tensor = torch.nn.functional.pad(
            image_tensor,
            (0, pad_w, 0, pad_h),
            mode="reflect" if pad_h < height and pad_w < width else "replicate",
        )

        mask_tensor = torch.nn.functional.pad(
            mask_tensor,
            (0, pad_w, 0, pad_h),
            mode="constant",
            value=0,
        )

        return image_tensor, mask_tensor, height, width

    def inpaint_mask(
        self,
        image_pil: Image.Image,
        mask_np: np.ndarray,
        seed: int = 1,
        verbose: bool = False,
        ocr_params: Optional[Dict] = None,
        strict_mask_clipping: bool = False,
        composite_clip_bbox: Optional[Tuple[int, int, int, int]] = None,
        luminance_match_masks: Optional[List[np.ndarray]] = None,
    ) -> Image.Image:
        """
        Inpaint mask using manga-finetuned Big-LaMa.

        Extra arguments are accepted so this has the same interface as
        the existing Flux inpainters.
        """

        mask_np = np.asarray(mask_np).astype(bool)

        if not np.any(mask_np):
            return image_pil

        rgb_image = image_pil.convert("RGB")

        img_w, img_h = rgb_image.size

        if mask_np.shape != (img_h, img_w):
            raise ValueError(
                f"Mask shape {mask_np.shape} does not match "
                f"image size {(img_h, img_w)}"
            )

        # Respect the pipeline's requested final clipping region.
        effective_mask = mask_np.copy()

        if composite_clip_bbox is not None:
            cx1, cy1, cx2, cy2 = composite_clip_bbox

            cx1 = max(0, min(img_w, int(cx1)))
            cx2 = max(0, min(img_w, int(cx2)))
            cy1 = max(0, min(img_h, int(cy1)))
            cy2 = max(0, min(img_h, int(cy2)))

            clip_mask = np.zeros_like(effective_mask)

            if cx2 > cx1 and cy2 > cy1:
                clip_mask[cy1:cy2, cx1:cx2] = True

            effective_mask &= clip_mask

        if not np.any(effective_mask):
            return image_pil

        # Find mask bounds.
        ys, xs = np.where(effective_mask)

        x1 = int(xs.min())
        x2 = int(xs.max()) + 1
        y1 = int(ys.min())
        y2 = int(ys.max()) + 1

        mask_width = x2 - x1
        mask_height = y2 - y1

        # Give LaMa surrounding artwork as context.
        context = max(64, max(mask_width, mask_height))
        context = min(context, 256)

        crop_x1 = max(0, x1 - context)
        crop_y1 = max(0, y1 - context)
        crop_x2 = min(img_w, x2 + context)
        crop_y2 = min(img_h, y2 + context)

        crop_pil = rgb_image.crop(
            (crop_x1, crop_y1, crop_x2, crop_y2)
        )

        crop_mask = effective_mask[
            crop_y1:crop_y2,
            crop_x1:crop_x2,
        ]

        image_np = np.asarray(crop_pil).astype(np.float32) / 255.0

        image_tensor = (
            torch.from_numpy(image_np)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.DEVICE)
        )

        mask_tensor = (
            torch.from_numpy(crop_mask.astype(np.float32))
            .unsqueeze(0)
            .unsqueeze(0)
            .to(self.DEVICE)
        )

        image_tensor, mask_tensor, original_h, original_w = (
            self._pad_to_mod(
                image_tensor,
                mask_tensor,
                self.PAD_MOD,
            )
        )

        self.load_models()

        log_message(
            f"  - LaMa Manga inpainting "
            f"{crop_x2 - crop_x1}x{crop_y2 - crop_y1}",
            verbose=verbose,
        )

        request_id = None
        if inspection_enabled():
            input_array = image_tensor[0].permute(1, 2, 0).detach().float().cpu().numpy()
            input_image = Image.fromarray(np.rint(np.clip(input_array, 0, 1) * 255).astype(np.uint8))
            request_id = _capture_flux_input(
                "LaMa Manga", input_image, mask_tensor,
                (crop_x1, crop_y1, crop_x2, crop_y2), seed,
            )

        with torch.inference_mode():
            generated = self.model(
                image_tensor,
                mask_tensor,
            )

        if request_id is not None:
            raw_array = generated[0].permute(1, 2, 0).detach().float().cpu().clamp(0, 1).numpy()
            _capture_flux_output(request_id, Image.fromarray(np.rint(raw_array * 255).astype(np.uint8)))

        generated = generated[
            :, :, :original_h, :original_w
        ]

        generated_np = (
            generated[0]
            .permute(1, 2, 0)
            .detach()
            .float()
            .cpu()
            .clamp(0, 1)
            .numpy()
        )

        generated_np = np.rint(
            generated_np * 255.0
        ).astype(np.uint8)

        # Critical: preserve every pixel outside the actual text mask.
        original_crop_np = np.asarray(crop_pil).copy()

        generated_np[~crop_mask] = original_crop_np[~crop_mask]

        generated_pil = Image.fromarray(generated_np)

        result = rgb_image.copy()

        result.paste(
            generated_pil,
            (crop_x1, crop_y1),
        )

        return result
