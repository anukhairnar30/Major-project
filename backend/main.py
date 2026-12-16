import base64
import logging
import time
from io import BytesIO

import numpy as np
import torch

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
)

from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from PIL import Image, UnidentifiedImageError

from .image_validation import validate_dermatology_image

from predict import (
    CLASS_NAMES,
    predict,
    transform,
    model,
)

from utils.explainability import generate_explanation

from .report import create_pdf_report


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================
# CLASS DESCRIPTIONS
# ============================================================

CLASS_DESCRIPTIONS = {
    "nv": "Melanocytic Nevi",
    "mel": "Melanoma",
    "bkl": "Benign Keratosis-like Lesions",
    "bcc": "Basal Cell Carcinoma",
    "akiec": "Actinic Keratoses / Intraepithelial Carcinoma",
    "vasc": "Vascular Lesions",
    "df": "Dermatofibroma",
}


# ============================================================
# CONFIGURATION
# ============================================================

ALLOWED_TYPES = {
    "image/jpeg",
    "image/png",
}

MAX_IMAGE_BYTES = 10 * 1024 * 1024


# ============================================================
# FASTAPI APP
# ============================================================

app = FastAPI(
    title="Dermatological Image Analysis API"
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        "http://localhost:5175",
        "http://127.0.0.1:5175",
        "http://localhost:5176",
        "http://127.0.0.1:5176",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ============================================================
# IMAGE TO BASE64
# ============================================================

def encode_image(image: Image.Image) -> str:

    buffer = BytesIO()

    image.save(
        buffer,
        format="PNG",
    )

    return base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_inputs(
    image: UploadFile,
    age: int,
    sex: str,
    localization: str,
) -> None:

    if image.content_type not in ALLOWED_TYPES:

        raise HTTPException(
            status_code=415,
            detail="Upload a JPG, JPEG, or PNG image.",
        )

    if not 0 <= age <= 120:

        raise HTTPException(
            status_code=422,
            detail="Age must be between 0 and 120.",
        )

    if sex not in {
        "Male",
        "Female",
        "Unknown",
    }:

        raise HTTPException(
            status_code=422,
            detail="Select a valid sex option.",
        )

    if not localization.strip():

        raise HTTPException(
            status_code=422,
            detail="Lesion localization is required.",
        )


# ============================================================
# READ IMAGE
# ============================================================

async def read_image(
    image: UploadFile,
) -> Image.Image:

    content = await image.read(
        MAX_IMAGE_BYTES + 1
    )

    if len(content) > MAX_IMAGE_BYTES:

        raise HTTPException(
            status_code=413,
            detail="Image must be 10 MB or smaller.",
        )

    try:

        return Image.open(
            BytesIO(content)
        ).convert("RGB")

    except (
        UnidentifiedImageError,
        OSError,
    ) as error:

        logger.warning(
            "Invalid image upload: %s",
            error,
        )

        raise HTTPException(
            status_code=415,
            detail="The uploaded file is not a valid image.",
        ) from error


# ============================================================
# MAIN ANALYSIS PIPELINE
# ============================================================

async def run_analysis(
    image: UploadFile,
    age: int,
    sex: str,
    localization: str,
    patient_id: str,
    patient_name: str,
    clinical_notes: str,
):

    total_start = time.perf_counter()

    # ========================================================
    # 1. INPUT VALIDATION
    # ========================================================

    validate_inputs(
        image,
        age,
        sex,
        localization,
    )

    if not patient_id.strip():

        raise HTTPException(
            status_code=422,
            detail="Patient ID is required.",
        )

    if not patient_name.strip():

        raise HTTPException(
            status_code=422,
            detail="Patient Name is required.",
        )

    # ========================================================
    # 2. READ ORIGINAL IMAGE
    # ========================================================

    original = await read_image(image)

    logger.info(
        "Image loaded successfully."
    )

    # ========================================================
    # 3. DERMATOLOGY IMAGE VALIDATION
    # ========================================================

    validation_start = time.perf_counter()

    validation = validate_dermatology_image(
        original
    )

    logger.info(
        "Image validation completed in %.2f seconds.",
        time.perf_counter() - validation_start,
    )

    if not validation.accepted:

        raise HTTPException(
            status_code=422,
            detail=validation.reason,
        )

    try:

        # ====================================================
        # 4. MODEL PREDICTION
        # ====================================================

        prediction_start = time.perf_counter()

        (
            predicted_index,
            predicted_class,
            confidence,
            probability_array,
        ) = predict(
            original,
            age,
            sex,
            localization,
        )

        logger.info(
            "Prediction completed in %.2f seconds.",
            time.perf_counter() - prediction_start,
        )

        # ====================================================
        # 6. MODEL DEVICE
        # ====================================================

        device = next(
            model.parameters()
        ).device

        logger.info(
            "Model device: %s",
            device,
        )

        # ====================================================
        # 6. ORIGINAL IMAGE FOR ATTENTION ROLLOUT
        # ====================================================

        image_tensor = transform(
            original
        ).unsqueeze(0).to(device)

        # ====================================================
        # 8. ATTENTION ROLLOUT
        #
        # Uses your existing Attention Rollout method.
        # NOT Grad-CAM.
        # ====================================================

        explanation_start = time.perf_counter()

        explanation = generate_explanation(
            model=model,
            img_tensor=image_tensor.squeeze(0),
            original_image=np.array(
                original
            ),
            device=device,
            discard_ratio=0.1,
        )

        logger.info(
            "Attention Rollout completed in %.2f seconds.",
            time.perf_counter() - explanation_start,
        )

        # ====================================================
        # 9. CREATE HEATMAP & LESION REGION IMAGES
        # ====================================================

        heatmap = explanation.get(
            "overlay"
        )

        original_with_bbox = explanation.get(
            "original_with_bbox"
        )

        lesion_bbox = explanation.get(
            "bbox"
        )

        if heatmap is not None:

            heatmap_image = Image.fromarray(
                heatmap
            )

        else:

            heatmap_image = None

        if original_with_bbox is not None:

            report_lesion_image = Image.fromarray(
                original_with_bbox
            )

        else:

            report_lesion_image = original

        # ====================================================
        # 10. TOTAL TIME
        # ====================================================

        logger.info(
            "TOTAL ANALYSIS TIME: %.2f seconds.",
            time.perf_counter() - total_start,
        )

    except Exception as error:

        logger.exception(
            "Prediction/explainability failed."
        )

        raise HTTPException(
            status_code=500,
            detail="The analysis could not be completed.",
        ) from error

    # ========================================================
    # RESULT
    # ========================================================

    result = {

        # ----------------------------------------------------
        # Prediction
        # ----------------------------------------------------

        "predicted_class":
            predicted_class,

        "class_name":
            CLASS_DESCRIPTIONS[
                predicted_class
            ],

        "confidence":
            round(
                float(confidence) * 100,
                2,
            ),

        "probabilities": {

            name:
                round(
                    float(
                        probability_array[index]
                    ) * 100,
                    2,
                )

            for index, name
            in enumerate(CLASS_NAMES)
        },

        # ----------------------------------------------------
        # Images
        # ----------------------------------------------------

        "original_image":
            encode_image(
                original
            ),

        "heatmap":
            (
                encode_image(
                    heatmap_image
                )
                if heatmap_image is not None
                else None
            ),

        "lesion_bbox": lesion_bbox,

        # ----------------------------------------------------
        # Patient information
        # ----------------------------------------------------

        "age":
            age,

        "sex":
            sex,

        "localization":
            localization,

        "patient_id":
            patient_id.strip(),

        "patient_name":
            patient_name.strip(),

        "clinical_notes":
            clinical_notes.strip(),
    }

    return (
        result,
        original,
        heatmap_image,
        report_lesion_image,
    )


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/api/health")
def health():

    return {
        "status": "ok"
    }


# ============================================================
# PREDICTION ENDPOINT
# ============================================================

@app.post("/api/predict")
async def predict_endpoint(
    image: UploadFile = File(...),
    age: int = Form(...),
    sex: str = Form(...),
    localization: str = Form(...),
    patient_id: str = Form(...),
    patient_name: str = Form(...),
    clinical_notes: str = Form(""),
):

    result, _, _, _ = await run_analysis(
        image=image,
        age=age,
        sex=sex,
        localization=localization,
        patient_id=patient_id,
        patient_name=patient_name,
        clinical_notes=clinical_notes,
    )

    return result


# ============================================================
# PDF REPORT ENDPOINT
# ============================================================

@app.post("/api/report")
async def report_endpoint(
    image: UploadFile = File(...),
    age: int = Form(...),
    sex: str = Form(...),
    localization: str = Form(...),
    patient_id: str = Form(...),
    patient_name: str = Form(...),
    clinical_notes: str = Form(""),
):

    result, original, heatmap_image, report_lesion_image = await run_analysis(
        image=image,
        age=age,
        sex=sex,
        localization=localization,
        patient_id=patient_id,
        patient_name=patient_name,
        clinical_notes=clinical_notes,
    )

    try:

        report = create_pdf_report(

            original_image=report_lesion_image,

            heatmap_image=heatmap_image,

            predicted_class=
                result["predicted_class"],

            class_name=
                result["class_name"],

            confidence=
                result["confidence"],

            probabilities=
                result["probabilities"],

            age=age,

            sex=sex,

            localization=localization,

            patient_id=
                result["patient_id"],

            patient_name=
                result["patient_name"],

            clinical_notes=
                result["clinical_notes"],
        )

    except Exception as error:

        logger.exception(
            "Report generation failed."
        )

        raise HTTPException(
            status_code=500,
            detail="The PDF report could not be generated.",
        ) from error

    return Response(
        content=report,
        media_type="application/pdf",
        headers={
            "Content-Disposition":
                "attachment; "
                "filename=dermatological-analysis-report.pdf"
        },
    )