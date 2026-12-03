"""Single-image end-to-end runner for the 7-stage ODD safety framework.

Designed for interactive live demos: loads all pre-trained models and
dataset calibrators once into ``PipelineContext``, then runs any uploaded
road photo sequentially through Stages 1-7 and returns structured results
plus base64-encoded visual overlays for each stage.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import os
import time
from typing import Any, Dict, List, Optional

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from src.common.paths import (
    ECOFUSION_DEEP_GATE_PATH,
    FEATURES_CSV,
    FEATURE_SCALER_PATH,
    MODELS_DIR,
    ODD_CLASSIFIER_PATH,
    ODD_COPULA_PATH,
    SEGNET_CHECKPOINT,
    TRAFFIC_DENSITY_THRESHOLDS_JSON,
    YOLO_WEIGHTS,
)
from src.decision.ecofusion_gate import (
    compute_stem_features,
    fit_deep_gate,
    profile_branch_latencies,
    run_ecofusion_gate,
)
from src.decision.feasibility_map import automation_level_from_score, compute_odd_score
from src.decision.sae_taxonomy import ADSStateMachine, LEVEL_NAMES, THIS_PROJECT_DDT, classify_sae_level
from src.monitoring.perception_monitor import run_perception_monitor
from src.odd.fuzzy_odd import (
    PDBreakpoints,
    calibrate_pd_breakpoints,
    classify_mu_odd,
    compose_scenario_label,
    defuzzify_mu_odd,
)
from src.odd.odd_boundary import (
    DEFAULT_ODD_VARIABLES,
    ODDCopulaModel,
    classify_odd_region,
    fit_odd_copula,
    odd_density,
)
from src.odd.odd_classifier import assign_mode, combine_stage_outputs
from src.odd.rss_safety import rss_minimum_safe_distance, rss_parameters_for_mu_odd
from src.odd.traffic_density import (
    TrafficDensityThresholds,
    calibrate_thresholds,
    classify_density,
    compute_vehicle_area_ratio,
)
from src.perception.data_pipeline import IMAGE_SIZE
from src.perception.feature_extraction import (
    CONF_THRESHOLD,
    LIVING_THINGS_CLASS_ID,
    NON_DRIVABLE_CLASS_ID,
    ROAD_CLASS_ID,
    TWO_WHEELERS,
    VEHICLES,
    PEDESTRIANS,
    compute_features,
    estimate_distance,
    run_detection,
)
from src.perception.lane_detection import compute_lane_features, detect_lanes
from src.perception.multi_stream_fusion import calibrate_references, compute_stream_reliabilities
from src.perception.segnet_model import DEVICE, load_segnet

ODD_LABEL_ENCODER_PATH = os.path.join(MODELS_DIR, "odd_label_encoder.pkl")

# Distinct BGR palette for the 8 IDD-Lite semantic classes
SEGNET_PALETTE_BGR = np.array(
    [
        [60, 180, 75],    # 0: drivable-area (green)
        [50, 130, 240],   # 1: non-drivable-area (orange)
        [60, 60, 230],    # 2: living-things (red)
        [235, 160, 40],   # 3: vehicles (blue)
        [180, 130, 70],   # 4: road-side-objects (steel)
        [140, 140, 140],  # 5: far-objects (gray)
        [235, 206, 135],  # 6: sky (light sky blue)
        [30, 30, 30],     # 7: unlabeled (dark)
    ],
    dtype=np.uint8,
)

CLASS_NAMES = [
    "Drivable Road",
    "Non-Drivable Area",
    "Living Things",
    "Vehicles",
    "Roadside Objects",
    "Far Objects",
    "Sky",
    "Unlabeled",
]


@dataclass
class PipelineContext:
    """Holds all loaded models and dataset-calibrated references."""

    segnet: torch.nn.Module
    yolo: YOLO
    odd_classifier: Any
    feature_scaler: Any
    label_encoder: Any
    copula: ODDCopulaModel
    deep_gate: Any
    density_thresholds: TrafficDensityThresholds
    pd_breakpoints: PDBreakpoints
    fusion_refs: Dict[str, Any]
    sae_level: int
    sae_level_name: str


def _encode_png_base64(img_bgr: np.ndarray) -> str:
    """Encodes a BGR numpy image as a data-URI PNG string."""
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError("Failed to encode image to PNG.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _build_segnet_overlay(img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Blends the semantic segmentation mask over the input BGR frame."""
    color_mask = SEGNET_PALETTE_BGR[np.clip(mask, 0, len(SEGNET_PALETTE_BGR) - 1)]
    return cv2.addWeighted(img_bgr, 0.52, color_mask, 0.48, 0)


def _build_detection_overlay(img_bgr: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
    """Draws YOLOv8 bounding boxes and labels on a copy of the input BGR frame."""
    canvas = img_bgr.copy()
    for det in detections:
        x, y, w, h = det["bbox"]
        cls_name = det["class"]
        conf = det["confidence"]
        if cls_name in VEHICLES:
            color = (60, 220, 80)
        elif cls_name in TWO_WHEELERS:
            color = (40, 165, 255)
        elif cls_name in PEDESTRIANS:
            color = (70, 70, 245)
        else:
            color = (220, 200, 60)

        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
        label = f"{cls_name} {conf:.2f}"
        cv2.putText(
            canvas,
            label,
            (x, max(12, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            color,
            1,
            cv2.LINE_AA,
        )
    return canvas


def load_pipeline_context() -> PipelineContext:
    """Loads all Stage 2-7 models and calibrators once for fast single-image inference."""
    segnet = load_segnet(SEGNET_CHECKPOINT, device=DEVICE)
    yolo = YOLO(YOLO_WEIGHTS)
    odd_classifier = joblib.load(ODD_CLASSIFIER_PATH)
    feature_scaler = joblib.load(FEATURE_SCALER_PATH)
    label_encoder = joblib.load(ODD_LABEL_ENCODER_PATH)

    if os.path.isfile(FEATURES_CSV):
        features_df = pd.read_csv(FEATURES_CSV).fillna(0)
    else:
        raise FileNotFoundError(f"Missing features CSV for calibration: {FEATURES_CSV}")

    copula = None
    if os.path.isfile(ODD_COPULA_PATH):
        try:
            copula = joblib.load(ODD_COPULA_PATH)
        except Exception:
            copula = None
    if copula is None:
        copula = fit_odd_copula(features_df, DEFAULT_ODD_VARIABLES)

    fusion_refs = calibrate_references(features_df)
    if os.path.isfile(ECOFUSION_DEEP_GATE_PATH):
        deep_gate = joblib.load(ECOFUSION_DEEP_GATE_PATH)
    else:
        from src.perception.multi_stream_fusion import fuse_dataframe

        deep_gate = fit_deep_gate(fuse_dataframe(features_df, fusion_refs))

    if os.path.isfile(TRAFFIC_DENSITY_THRESHOLDS_JSON):
        density_thresholds = TrafficDensityThresholds.load(TRAFFIC_DENSITY_THRESHOLDS_JSON)
    else:
        density_thresholds = TrafficDensityThresholds(low_medium=0.14, medium_high=0.42, high_congested=0.84)

    pd_breakpoints = calibrate_pd_breakpoints(features_df["wetness"].tolist())
    sae_level = classify_sae_level(THIS_PROJECT_DDT)

    return PipelineContext(
        segnet=segnet,
        yolo=yolo,
        odd_classifier=odd_classifier,
        feature_scaler=feature_scaler,
        label_encoder=label_encoder,
        copula=copula,
        deep_gate=deep_gate,
        density_thresholds=density_thresholds,
        pd_breakpoints=pd_breakpoints,
        fusion_refs=fusion_refs,
        sae_level=sae_level,
        sae_level_name=LEVEL_NAMES[sae_level],
    )


def run_single_image_pipeline(
    image_bgr: np.ndarray,
    ctx: PipelineContext,
    run_monitor: bool = True,
    ego_speed_mps: float = 10.0,
) -> Dict[str, Any]:
    """Runs a single BGR image through Stages 1-7 and returns structured outputs."""
    t_start = time.perf_counter()
    orig_h, orig_w = image_bgr.shape[:2]

    # ------------------------------------------------------------------
    # STAGE 1: Input Data
    # ------------------------------------------------------------------
    img_resized = cv2.resize(image_bgr, IMAGE_SIZE)
    stage1 = {
        "original_width": int(orig_w),
        "original_height": int(orig_h),
        "model_input_size": [int(IMAGE_SIZE[0]), int(IMAGE_SIZE[1])],
        "mean_brightness": round(float(np.mean(img_resized)), 2),
        "contrast_std": round(float(np.std(img_resized)), 2),
        "preview_b64": _encode_png_base64(img_resized),
    }

    # ------------------------------------------------------------------
    # STAGE 2: Perception Layer (SegNet + YOLOv8 + Lanes + 22 ODD Features + Fusion)
    # ------------------------------------------------------------------
    img_t = torch.tensor(img_resized).permute(2, 0, 1).float().unsqueeze(0).to(DEVICE) / 255.0
    ctx.segnet.eval()
    with torch.no_grad():
        seg_out = ctx.segnet(img_t)
    mask = seg_out.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    detections = run_detection(img_resized, ctx.yolo)
    features_22 = compute_features(img_resized, mask, detections)

    lane_res = detect_lanes(img_resized, mask)
    lane_feats = compute_lane_features(lane_res)

    class_breakdown = {}
    total_px = float(mask.size)
    for idx, cname in enumerate(CLASS_NAMES):
        pct = float(np.sum(mask == idx) / total_px * 100.0)
        class_breakdown[cname] = round(pct, 2)

    det_items = []
    for d in detections:
        if d["confidence"] >= CONF_THRESHOLD:
            det_items.append(
                {
                    "class": d["class"],
                    "confidence": round(float(d["confidence"]), 3),
                    "bbox": d["bbox"],
                    "est_distance_m": round(float(estimate_distance(d["bbox"][3])), 2),
                }
            )

    reliabilities = compute_stream_reliabilities(pd.Series(features_22), ctx.fusion_refs)
    fused_confidence = float(np.mean(list(reliabilities.values()))) if reliabilities else 0.0

    stage2 = {
        "segnet_overlay_b64": _encode_png_base64(_build_segnet_overlay(img_resized, mask)),
        "detection_overlay_b64": _encode_png_base64(_build_detection_overlay(img_resized, detections)),
        "class_breakdown_pct": class_breakdown,
        "detections": det_items,
        "lane_features": {k: round(float(v), 3) for k, v in lane_feats.items()},
        "features_22": {
            k: round(float(v), 4) if isinstance(v, (int, float, np.floating, np.integer)) else v
            for k, v in features_22.items()
        },
        "stream_reliabilities": {k: round(float(v), 4) for k, v in reliabilities.items()},
        "fused_confidence": round(fused_confidence, 4),
    }

    # ------------------------------------------------------------------
    # STAGE 3: Traffic Density Estimation
    # ------------------------------------------------------------------
    veh_area_ratio = compute_vehicle_area_ratio(
        features_22["vehicle_count"],
        features_22["num_two_wheelers"],
        features_22["num_autorickshaws"],
    )
    traffic_level = classify_density(veh_area_ratio, ctx.density_thresholds)
    stage3 = {
        "vehicle_area_ratio": round(float(veh_area_ratio), 4),
        "traffic_density_level": traffic_level,
        "confident_object_count": int(features_22["traffic_density"]),
        "thresholds": {
            "low_medium": round(float(ctx.density_thresholds.low_medium), 4),
            "medium_high": round(float(ctx.density_thresholds.medium_high), 4),
            "high_congested": round(float(ctx.density_thresholds.high_congested), 4),
        },
    }

    # ------------------------------------------------------------------
    # STAGE 4: Scenario Classification (Fuzzy ODD)
    # ------------------------------------------------------------------
    memberships = classify_mu_odd(float(features_22["wetness"]), ctx.pd_breakpoints)
    mu_odd_label = defuzzify_mu_odd(memberships)
    scenario_label = compose_scenario_label(mu_odd_label, traffic_level)
    stage4 = {
        "wetness_proxy": round(float(features_22["wetness"]), 2),
        "memberships": {k: round(float(v), 3) for k, v in memberships.items()},
        "mu_odd_label": mu_odd_label,
        "scenario_label": scenario_label,
    }

    # ------------------------------------------------------------------
    # STAGE 5: ODD Mapping & RSS Safety
    # ------------------------------------------------------------------
    copula_sample = {v: float(features_22.get(v, 0.0)) for v in ctx.copula.variables}
    density_val = float(odd_density(ctx.copula, copula_sample))
    odd_region = classify_odd_region(ctx.copula, copula_sample)

    rss_params = rss_parameters_for_mu_odd(mu_odd_label)
    d_min_rss = float(rss_minimum_safe_distance(ego_speed_mps, ego_speed_mps * 0.8, rss_params))
    lead_dist = float(features_22["lead_vehicle_distance"])
    rss_safe = (lead_dist == 0.0) or (lead_dist >= d_min_rss)
    stage5 = {
        "odd_region": odd_region,
        "copula_density": round(density_val, 6),
        "copula_variables": copula_sample,
        "rss_min_safe_distance_m": round(d_min_rss, 2),
        "lead_vehicle_distance_m": round(lead_dist, 2),
        "rss_safe": bool(rss_safe),
    }

    # ------------------------------------------------------------------
    # STAGE 6: Real-Time Performance Monitoring
    # ------------------------------------------------------------------
    if run_monitor:
        mon = run_perception_monitor(img_resized, ctx.segnet, ctx.yolo, num_checks=4)
        mon_state = mon.state
        stage6 = {
            "state": mon_state,
            "max_consecutive_bad": int(mon.max_consecutive_bad),
            "checks": [
                {
                    "mask_iou": round(float(c.mask_iou), 3),
                    "confidence_drop": round(float(c.confidence_drop), 3),
                    "is_bad": bool(c.is_bad),
                }
                for c in mon.checks
            ],
        }
    else:
        mon_state = "Nominal"
        stage6 = {
            "state": "Skipped (Fast Mode)",
            "max_consecutive_bad": 0,
            "checks": [],
        }

    # ------------------------------------------------------------------
    # STAGE 7: Decision System (ODD Classifier + EcoFusion Gate + Readiness)
    # ------------------------------------------------------------------
    raw_df = pd.DataFrame([features_22])
    # Ensure columns align with the scaler's training columns
    for col in ctx.feature_scaler.feature_columns:
        if col not in raw_df.columns:
            raw_df[col] = 0.0
    scaled_df = ctx.feature_scaler.transform(raw_df)

    if hasattr(ctx.odd_classifier, "feature_names_in_"):
        clf_input = scaled_df[list(ctx.odd_classifier.feature_names_in_)]
    else:
        clf_input = scaled_df

    pred_idx = int(ctx.odd_classifier.predict(clf_input)[0])
    base_mode = str(ctx.label_encoder.inverse_transform([pred_idx])[0])
    probs = ctx.odd_classifier.predict_proba(clf_input)[0]
    class_probs = {
        str(cls_name): round(float(p), 3)
        for cls_name, p in zip(ctx.label_encoder.classes_, probs)
    }

    _MODE_ALIAS = {
        "normal": "Normal",
        "ads_engaged": "Normal",
        "degraded": "Degraded",
        "driver_warning": "Degraded",
        "takeover": "Takeover",
        "minimal_risk_maneuver": "Takeover",
    }
    normalized_base_mode = _MODE_ALIAS.get(base_mode.lower(), "Degraded")
    rule_base_mode = assign_mode(scaled_df.iloc[0])
    final_mode = combine_stage_outputs(normalized_base_mode, odd_region, mon_state if run_monitor else "Nominal")
    odd_score = float(compute_odd_score(scaled_df.iloc[0]))
    auto_level = automation_level_from_score(odd_score)

    ads_sm = ADSStateMachine()
    ads_state = ads_sm.step(within_odd=(final_mode != "Takeover"), driver_responsive=True).value

    stem = compute_stem_features(img_resized)
    branch_latencies = profile_branch_latencies(img_resized, ctx.segnet, ctx.yolo)
    ecofusion = run_ecofusion_gate(stem, ctx.deep_gate, branch_latencies, lambda_e=0.1)

    stage7 = {
        "base_classifier_mode": base_mode,
        "rule_base_mode": rule_base_mode,
        "class_probabilities": class_probs,
        "final_mode": final_mode,
        "ads_state": ads_state,
        "odd_score": round(odd_score, 1),
        "automation_level": auto_level,
        "sae_level": f"SAE Level {ctx.sae_level} ({ctx.sae_level_name})",
        "ecofusion_selected_branches": sorted(list(ecofusion.selected_config)),
        "ecofusion_energy_cost": round(float(ecofusion.joint_loss), 4),
        "branch_latencies_ms": {k: round(float(v) * 1000.0, 2) for k, v in branch_latencies.items()},
    }

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    return {
        "elapsed_ms": round(elapsed_ms, 1),
        "stage1": stage1,
        "stage2": stage2,
        "stage3": stage3,
        "stage4": stage4,
        "stage5": stage5,
        "stage6": stage6,
        "stage7": stage7,
    }
