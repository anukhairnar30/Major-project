import torch
import torch.nn.functional as F
import numpy as np
import cv2


# ============================================================
# ORIGINAL VIТ ATTENTION CAPTURE
# ============================================================

def enable_attention_capture(vit_backbone):
    """
    Force ViT blocks to use manual (non-fused) attention
    so hooks can capture attention weights.
    """
    attn_maps = []
    hooks = []

    def hook_fn(module, input, output):
        attn_maps.append(output.detach())

    for block in vit_backbone.blocks:
        block.attn.fused_attn = False

        h = block.attn.attn_drop.register_forward_hook(hook_fn)
        hooks.append(h)

    return attn_maps, hooks


def remove_hooks(hooks):
    for h in hooks:
        h.remove()


# ============================================================
# ORIGINAL ATTENTION ROLLOUT
# ============================================================

@torch.no_grad()
def attention_rollout(
    attn_maps,
    discard_ratio=0.1,
    head_fusion="mean"
):
    """
    Original Attention Rollout logic.

    Steps:
    1. Fuse attention heads
    2. Discard lowest attention values
    3. Add identity matrix
    4. Normalize
    5. Multiply attention across ViT layers
    """

    result = None

    for attn in attn_maps:

        # ----------------------------------------------------
        # Head fusion
        # ----------------------------------------------------
        if head_fusion == "mean":
            attn_fused = attn.mean(dim=1)

        elif head_fusion == "max":
            attn_fused = attn.max(dim=1)[0]

        else:
            attn_fused = attn.min(dim=1)[0]

        # ----------------------------------------------------
        # Discard lowest attention
        # ----------------------------------------------------
        if discard_ratio > 0:

            flat = attn_fused.view(
                attn_fused.size(0),
                -1
            )

            n_discard = int(
                flat.size(-1) * discard_ratio
            )

            if n_discard > 0:

                low_idx = flat.topk(
                    n_discard,
                    dim=-1,
                    largest=False
                ).indices

                flat.scatter_(
                    -1,
                    low_idx,
                    0.0
                )

        # ----------------------------------------------------
        # Add identity matrix
        # ----------------------------------------------------
        I = torch.eye(
            attn_fused.size(-1),
            device=attn_fused.device
        ).unsqueeze(0)

        a = (attn_fused + I) / 2

        # ----------------------------------------------------
        # Normalize
        # ----------------------------------------------------
        a = a / a.sum(
            dim=-1,
            keepdim=True
        )

        # ----------------------------------------------------
        # Rollout across layers
        # ----------------------------------------------------
        result = (
            a
            if result is None
            else torch.matmul(a, result)
        )

    return result


# ============================================================
# ORIGINAL HEATMAP GENERATION
# ============================================================

def get_attention_heatmap(
    model,
    img_tensor,
    device,
    discard_ratio=0.1
):
    """
    Generate Attention Rollout heatmap
    for one uploaded image.
    """

    model.eval()

    # Capture attention from ViT backbone
    attn_maps, hooks = enable_attention_capture(
        model.backbone
    )

    try:

        with torch.no_grad():

            _ = model.backbone.forward_features(
                img_tensor.unsqueeze(0).to(device)
            )

    finally:

        remove_hooks(hooks)

    # --------------------------------------------------------
    # Attention rollout
    # --------------------------------------------------------

    rollout = attention_rollout(
        attn_maps,
        discard_ratio=discard_ratio,
        head_fusion="mean"
    )

    # --------------------------------------------------------
    # CLS token attention to patch tokens
    # --------------------------------------------------------

    cls_attn = rollout[0, 0, 1:]

    # --------------------------------------------------------
    # ViT patch grid
    # --------------------------------------------------------

    grid_size = int(
        cls_attn.shape[0] ** 0.5
    )

    heatmap = cls_attn.reshape(
        grid_size,
        grid_size
    ).cpu().numpy()

    # --------------------------------------------------------
    # Normalize heatmap
    # --------------------------------------------------------

    heatmap = heatmap / (
        heatmap.max() + 1e-8
    )

    return heatmap


# ============================================================
# HEATMAP OVERLAY
# ============================================================

def create_heatmap_overlay(
    original_image,
    heatmap,
    alpha=0.5
):
    """
    Resize Attention Rollout heatmap and
    overlay it on the original image.
    """

    # Convert image to numpy
    if isinstance(original_image, torch.Tensor):

        image = (
            original_image
            .detach()
            .cpu()
            .permute(1, 2, 0)
            .numpy()
        )

    else:

        image = np.array(
            original_image
        )

    # --------------------------------------------------------
    # Make sure image is uint8
    # --------------------------------------------------------

    if image.max() <= 1.0:

        image = (
            image * 255
        ).clip(0, 255).astype(
            np.uint8
        )

    else:

        image = image.astype(
            np.uint8
        )

    # --------------------------------------------------------
    # Resize heatmap to image size
    # --------------------------------------------------------

    heatmap_resized = cv2.resize(
        heatmap,
        (
            image.shape[1],
            image.shape[0]
        )
    )

    # --------------------------------------------------------
    # Convert to 0-255
    # --------------------------------------------------------

    heatmap_uint8 = (
        heatmap_resized * 255
    ).clip(
        0,
        255
    ).astype(
        np.uint8
    )

    # --------------------------------------------------------
    # Original code uses JET
    # --------------------------------------------------------

    heatmap_color = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    # OpenCV BGR -> RGB
    heatmap_color = cv2.cvtColor(
        heatmap_color,
        cv2.COLOR_BGR2RGB
    )

    # --------------------------------------------------------
    # Overlay
    # --------------------------------------------------------

    overlay = cv2.addWeighted(
        image,
        1 - alpha,
        heatmap_color,
        alpha,
        0
    )

    return overlay


# ============================================================
# BOUNDING BOX FROM HEATMAP
# ============================================================

def compute_lesion_bbox(heatmap, original_image=None):
    """
    Compute an exact bounding box around the entire lesion area across diverse skin images.
    Uses LAB color space distance from background skin + Model Attention + Otsu Thresholding.
    """
    if heatmap is None or heatmap.max() == 0:
        return None

    H, W = 224, 224
    heatmap_resized = cv2.resize(heatmap, (W, H))

    # 1. Smooth model attention heatmap
    hm_blur = cv2.GaussianBlur(heatmap_resized, (15, 15), 0)
    hm_norm = (hm_blur - hm_blur.min()) / (hm_blur.max() - hm_blur.min() + 1e-8)

    # 2. Extract LAB Color Distance from surrounding background skin
    cs_norm = np.zeros((H, W), dtype=np.float32)
    if original_image is not None:
        if isinstance(original_image, torch.Tensor):
            img_np = original_image.detach().cpu().permute(1, 2, 0).numpy()
            if img_np.max() <= 1.0:
                img_np = (img_np * 255).astype(np.uint8)
        else:
            img_np = np.array(original_image, dtype=np.uint8)

        img_working = cv2.resize(img_np, (W, H))
        if len(img_working.shape) == 3:
            lab = cv2.cvtColor(img_working, cv2.COLOR_RGB2LAB)
            L, a, b = cv2.split(lab)

            # Estimate healthy background skin color from outer image frame
            border = np.ones((H, W), dtype=bool)
            border[10:H-10, 10:W-10] = False
            bg_a = np.median(a[border])
            bg_L = np.median(L[border])

            # Measure difference in redness (a*) and lightness (L*)
            diff_a = np.abs(a.astype(np.float32) - bg_a)
            diff_L = np.abs(L.astype(np.float32) - bg_L)
            color_saliency = 0.65 * diff_a + 0.35 * diff_L
            s_min, s_max = color_saliency.min(), color_saliency.max()
            if s_max > s_min:
                cs_norm = (color_saliency - s_min) / (s_max - s_min + 1e-8)

    # 3. Fuse Visual Lesion Saliency (60%) and Model Attention (40%)
    if original_image is not None and cs_norm.max() > 0:
        fused = 0.6 * cs_norm + 0.4 * hm_norm
    else:
        fused = hm_norm

    fused_blur = cv2.GaussianBlur(fused, (11, 11), 0)

    # 4. Otsu Automatic Thresholding for optimal lesion segmentation
    fused_uint8 = (fused_blur * 255).astype(np.uint8)
    _, binary = cv2.threshold(fused_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 5. Morphological Closing to ensure entire lesion body is enclosed
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # 6. Select contour containing the lesion peak or largest lesion region
    center_y, center_x = H / 2.0, W / 2.0
    best_cnt = None
    best_score = -1.0

    for cnt in contours:
        mask = np.zeros((H, W), dtype=np.uint8)
        cv2.drawContours(mask, [cnt], -1, 255, -1)
        area = cv2.contourArea(cnt)
        if area < 50:
            continue

        # Score based on fused intensity sum & distance to center
        M = cv2.moments(cnt)
        if M['m00'] > 0:
            cx = M['m10'] / M['m00']
            cy = M['m01'] / M['m00']
            dist_to_center = np.hypot(cx - center_x, cy - center_y)
        else:
            dist_to_center = 100.0

        score = np.sum(fused[mask > 0]) / (1.0 + 0.005 * dist_to_center)
        if score > best_score:
            best_score = score
            best_cnt = cnt

    if best_cnt is None:
        best_cnt = max(contours, key=cv2.contourArea)

    x, y, w, h = cv2.boundingRect(best_cnt)

    # 7. Add 7% padding so the box comfortably frames the entire lesion
    pad_x = int(W * 0.07)
    pad_y = int(H * 0.07)

    x = max(0, x - pad_x)
    y = max(0, y - pad_y)
    w = min(W - x, w + 2 * pad_x)
    h = min(H - y, h + 2 * pad_y)

    return {
        "x": round(x / W, 4),
        "y": round(y / H, 4),
        "w": round(w / W, 4),
        "h": round(h / H, 4),
    }


# ============================================================
# BOUNDING BOX DRAWING ON OVERLAY
# ============================================================

def draw_dashed_line(img, pt1, pt2, color, thickness=2, dash_len=8, gap_len=4):
    """Draw a dashed line between pt1 and pt2 using OpenCV."""
    dist = np.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1])
    if dist == 0:
        return
    dx = (pt2[0] - pt1[0]) / dist
    dy = (pt2[1] - pt1[1]) / dist

    curr = 0.0
    while curr < dist:
        end = min(curr + dash_len, dist)
        p1 = (int(pt1[0] + dx * curr), int(pt1[1] + dy * curr))
        p2 = (int(pt1[0] + dx * end), int(pt1[1] + dy * end))
        cv2.line(img, p1, p2, color, thickness, lineType=cv2.LINE_AA)
        curr += dash_len + gap_len


def draw_lesion_bbox_on_overlay(image_array, bbox, label="Detected Lesion"):
    """
    Draw a red dashed bounding box and a 'Detected Lesion' tag on the RGB image.
    """
    if bbox is None:
        return image_array

    img = image_array.copy()
    h, w = img.shape[0], img.shape[1]

    x1 = int(bbox["x"] * w)
    y1 = int(bbox["y"] * h)
    x2 = int((bbox["x"] + bbox["w"]) * w)
    y2 = int((bbox["y"] + bbox["h"]) * h)

    red_color = (255, 42, 42)
    thickness = max(2, int(min(h, w) * 0.005))
    dash_len = max(6, int(min(h, w) * 0.02))
    gap_len = max(4, int(min(h, w) * 0.012))

    # Draw dashed rectangle
    draw_dashed_line(img, (x1, y1), (x2, y1), red_color, thickness, dash_len, gap_len)
    draw_dashed_line(img, (x2, y1), (x2, y2), red_color, thickness, dash_len, gap_len)
    draw_dashed_line(img, (x2, y2), (x1, y2), red_color, thickness, dash_len, gap_len)
    draw_dashed_line(img, (x1, y2), (x1, y1), red_color, thickness, dash_len, gap_len)

    return img


# ============================================================
# DASHBOARD EXPLANATION FUNCTION
# ============================================================

def generate_explanation(
    model,
    img_tensor,
    original_image,
    device,
    discard_ratio=0.1
):
    """
    Main function used by the dashboard.

    Input:
        model          -> trained MultimodalHybridViT
        img_tensor     -> preprocessed uploaded image
        original_image -> original uploaded image
        device         -> CPU / CUDA

    Output:
        heatmap
        overlay
        overlay_with_bbox
        bbox
    """

    # --------------------------------------------------------
    # Generate original Attention Rollout heatmap
    # --------------------------------------------------------

    heatmap = get_attention_heatmap(
        model=model,
        img_tensor=img_tensor,
        device=device,
        discard_ratio=discard_ratio
    )

    # --------------------------------------------------------
    # Create overlay
    # --------------------------------------------------------

    overlay = create_heatmap_overlay(
        original_image=original_image,
        heatmap=heatmap,
        alpha=0.5
    )

    # --------------------------------------------------------
    # Compute lesion bounding box (Hybrid Model + Visual Saliency)
    # --------------------------------------------------------

    bbox = compute_lesion_bbox(
        heatmap=heatmap,
        original_image=original_image,
    )

    # --------------------------------------------------------
    # Draw bounding box on original image for export/burn-in
    # --------------------------------------------------------

    if isinstance(original_image, torch.Tensor):
        orig_np = original_image.detach().cpu().permute(1, 2, 0).numpy()
        if orig_np.max() <= 1.0:
            orig_np = (orig_np * 255).astype(np.uint8)
    else:
        orig_np = np.array(original_image, dtype=np.uint8)

    original_with_bbox = (
        draw_lesion_bbox_on_overlay(orig_np, bbox)
        if bbox is not None
        else orig_np
    )

    return {
        "heatmap": heatmap,
        "overlay": overlay,
        "original_with_bbox": original_with_bbox,
        "bbox": bbox,
    }