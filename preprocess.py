#!/usr/bin/env python3
"""
HaMeR preprocessing pipeline for FPdata 2-camera setup (ZED2i + RealSense D435).

This script:
1. Runs HaMeR on RGB images from both cameras
2. Triangulates 3D hand keypoints using RANSAC
3. Saves results to the traj/ folder

Usage:
    conda activate hamer
    python preprocess.py --data_path /path/to/data/Jmanip1

Input structure:
    data/Jmanip1/
        zed/rgb/*.png           (cam1 - ZED2i)
        realsense/rgb/*.png     (cam2 - RealSense, already rotated 180°)

Output structure:
    data/Jmanip1/
        zed/processed/          HaMeR 2D keypoints
        realsense/processed/    HaMeR 2D keypoints
        traj/
            righthand_3d_keypoints.npy
            eef_pose.npy
            retarget_gripper_action.npy
"""

import os
import sys
import warnings

# Suppress annoying warnings from dependencies
warnings.filterwarnings("ignore", message="apex is not installed")
warnings.filterwarnings("ignore", message="Importing from timm.models.layers is deprecated")
warnings.filterwarnings("ignore", message="pkg_resources is deprecated")
warnings.filterwarnings("ignore", message="Fail to import.*MultiScaleDeformableAttention")
warnings.filterwarnings("ignore", message="You are using a MANO model")

import argparse
import time
import numpy as np
import cv2
from pathlib import Path
from natsort import natsorted
import torch

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "cam_calib"))


# =============================================================================
# CONFIGURATION
# =============================================================================
# Camera IDs (must match calibration files)
CAMERA_IDS = [1, 2]  # cam1 = ZED, cam2 = RealSense
CAMERA_NAMES = {1: "zed", 2: "realsense"}

# Calibration path (relative to this file)
CALIBRATION_PATH = Path(__file__).parent.parent / "cam_calib"

# HaMeR settings
LIGHT_BLUE = (0.65098039, 0.74117647, 0.85882353)

# Gripper settings (for retargeting)
MAX_GRIPPER_WIDTH = 0.08500000089406967  # robotiq 2f-85


# =============================================================================
# CALIBRATION LOADING
# =============================================================================
def load_intrinsics(calib_path: Path, cam_ids: list) -> list:
    """
    Load camera intrinsics from calibration folder.
    
    Args:
        calib_path: Path to calibration folder
        cam_ids: List of camera IDs [1, 2]
    
    Returns:
        List of 3x3 intrinsic matrices
    """
    intrinsics_list = []
    for cam_id in cam_ids:
        intrinsics_path = calib_path / f"cam{cam_id}_intrinsics.npy"
        if not intrinsics_path.exists():
            raise FileNotFoundError(f"Intrinsics not found: {intrinsics_path}")
        intrinsics = np.load(intrinsics_path)
        intrinsics_list.append(intrinsics)
        print(f"[INFO] Loaded cam{cam_id} intrinsics from {intrinsics_path}")
    return intrinsics_list


def load_extrinsics(calib_path: Path, cam_ids: list) -> list:
    """
    Load camera extrinsics (T_world_from_camera) from calibration folder.
    
    Args:
        calib_path: Path to calibration folder
        cam_ids: List of camera IDs [1, 2]
    
    Returns:
        List of 4x4 transformation matrices
    """
    extrinsics_list = []
    for cam_id in cam_ids:
        extrinsics_path = calib_path / f"cam{cam_id}_extrinsics.npy"
        if not extrinsics_path.exists():
            raise FileNotFoundError(f"Extrinsics not found: {extrinsics_path}")
        extrinsics = np.load(extrinsics_path)
        extrinsics_list.append(extrinsics)
        print(f"[INFO] Loaded cam{cam_id} extrinsics from {extrinsics_path}")
    return extrinsics_list


# =============================================================================
# HAMER RECONSTRUCTION
# =============================================================================
def run_hamer_reconstruction(cam_images_path: Path, out_folder: Path, skip_if_exists: bool = True):
    """
    Run HaMeR on images from a single camera.
    
    Args:
        cam_images_path: Path to RGB images folder
        out_folder: Path to output processed folder
        skip_if_exists: If True, skip processing if output already exists
    """
    # Check if already processed
    if skip_if_exists and out_folder.exists():
        # Check if there are already processed .npz files
        existing_npz = list(out_folder.glob("*.npz"))
        if len(existing_npz) > 0:
            print(f"[INFO] Skipping {cam_images_path} - already processed ({len(existing_npz)} files in {out_folder})")
            return
    
    # Import HaMeR modules (only when needed to avoid import errors in other envs)
    import hamer
    
    # Fix CACHE_DIR_HAMER to use absolute path BEFORE importing other modules
    # (relative paths break when CWD changes)
    hamer_dir = Path(hamer.__file__).parent.parent
    abs_cache_dir = (hamer_dir / "_DATA").resolve()
    import hamer.configs as hamer_configs
    hamer_configs.CACHE_DIR_HAMER = str(abs_cache_dir)
    print(f"[INFO] Using HaMeR data directory: {abs_cache_dir}")
    
    # Now import modules that depend on CACHE_DIR_HAMER
    from hamer.configs import CACHE_DIR_HAMER
    from hamer.datasets.vitdet_dataset import ViTDetDataset, DEFAULT_MEAN, DEFAULT_STD
    from hamer.models import HAMER, download_models, load_hamer
    from hamer.utils import recursive_to
    from hamer.utils.renderer import Renderer, cam_crop_to_full
    from hamer.utils.utils_detectron2 import DefaultPredictor_Lazy
    from detectron2.config import LazyConfig
    from vitpose_model import ViTPoseModel
    
    # Construct checkpoint path with absolute path
    checkpoint_path = str(abs_cache_dir / "hamer_ckpts" / "checkpoints" / "hamer.ckpt")

    download_models(CACHE_DIR_HAMER)
    model, model_cfg = load_hamer(checkpoint_path)

    # Setup HaMeR model
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = model.to(device)
    model.eval()

    # Setup detector
    cfg_path = Path(hamer.__file__).parent / "configs" / "cascade_mask_rcnn_vitdet_h_75ep.py"
    detectron2_cfg = LazyConfig.load(str(cfg_path))
    detectron2_cfg.train.init_checkpoint = "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl"
    for i in range(3):
        detectron2_cfg.model.roi_heads.box_predictors[i].test_score_thresh = 0.25
    detector = DefaultPredictor_Lazy(detectron2_cfg)

    # Keypoint detector
    cpm = ViTPoseModel(device)

    # Renderer
    renderer = Renderer(model_cfg, faces=model.mano.faces)

    out_folder.mkdir(parents=True, exist_ok=True)

    # Get image paths (support both .png and .jpg)
    img_paths = list(cam_images_path.glob("*.png")) + list(cam_images_path.glob("*.jpg"))
    img_paths = [p for p in img_paths if not str(p).endswith("depth.jpg")]
    img_paths = natsorted(img_paths)

    print(f"[INFO] Processing {len(img_paths)} images from {cam_images_path}")
    
    total_images = len(img_paths)
    start_time = time.time()

    for img_idx, img_path in enumerate(img_paths):
        # Print progress with ETA
        if img_idx > 0:
            elapsed = time.time() - start_time
            avg_time_per_img = elapsed / img_idx
            remaining = (total_images - img_idx) * avg_time_per_img
            eta_min, eta_sec = divmod(int(remaining), 60)
            print(f"\r[{img_idx+1}/{total_images}] ETA: {eta_min}m {eta_sec}s", end="", flush=True)
        else:
            print(f"\r[{img_idx+1}/{total_images}] Processing...", end="", flush=True)
        
        img_cv2 = cv2.imread(str(img_path))
        if img_cv2 is None:
            print(f"[WARN] Failed to read {img_path}")
            continue

        # Detect humans
        det_out = detector(img_cv2)
        img = img_cv2.copy()[:, :, ::-1]  # BGR to RGB

        det_instances = det_out["instances"]
        valid_idx = (det_instances.pred_classes == 0) & (det_instances.scores > 0.5)
        pred_bboxes = det_instances.pred_boxes.tensor[valid_idx].cpu().numpy()
        pred_scores = det_instances.scores[valid_idx].cpu().numpy()

        # Detect hand keypoints
        vitposes_out = cpm.predict_pose(
            img,
            [np.concatenate([pred_bboxes, pred_scores[:, None]], axis=1)],
        )

        bboxes = []
        is_right = []

        # ONLY detect RIGHT hand - ignore left hands entirely
        for vitposes in vitposes_out:
            right_hand_keyp = vitposes["keypoints"][-21:]

            # Right hand only
            keyp = right_hand_keyp
            valid = keyp[:, 2] > 0.5
            if sum(valid) > 3:
                bbox = [keyp[valid, 0].min(), keyp[valid, 1].min(),
                        keyp[valid, 0].max(), keyp[valid, 1].max()]
                bboxes.append(bbox)
                is_right.append(1)

        if len(bboxes) == 0:
            # No hands detected - save NaN keypoints
            img_fn = img_path.stem
            np.save(out_folder / f"{img_fn}_righthand_keypoints.npy", 
                   np.full((21, 2), np.nan))
            continue

        boxes = np.stack(bboxes)
        right = np.stack(is_right)

        # Run HaMeR
        dataset = ViTDetDataset(model_cfg, img_cv2, boxes, right, rescale_factor=2.0)
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=8, shuffle=False, num_workers=0
        )

        for batch in dataloader:
            batch = recursive_to(batch, device)
            with torch.no_grad(), torch.amp.autocast('cuda'):
                out = model(batch)

            # Since we only detect right hands, all entries are right hands
            box_center = batch["box_center"].float()
            box_size = batch["box_size"].float()
            img_size = batch["img_size"].float()

            # Extract right hand 2D keypoints (take first detection if multiple)
            try:
                # All detections are right hands now, take the first one
                right_keypoints_2d = (
                    out["pred_keypoints_2d"][0] * box_size[0]
                    + box_center[0].reshape(1, 2)
                ).cpu().numpy()
            except Exception:
                right_keypoints_2d = np.full((21, 2), np.nan)

            # Extract MANO params
            try:
                right_mano_params = {
                    "global_orient": out["pred_mano_params"]["global_orient"][0]
                        .squeeze().cpu().numpy(),
                    "hand_pose": out["pred_mano_params"]["hand_pose"][0]
                        .squeeze().cpu().numpy(),
                    "betas": out["pred_mano_params"]["betas"][0]
                        .squeeze().cpu().numpy(),
                }
            except Exception:
                right_mano_params = None

            # Save results
            img_fn = img_path.stem
            np.save(out_folder / f"{img_fn}_righthand_keypoints.npy", right_keypoints_2d)
            if right_mano_params is not None:
                np.save(out_folder / f"{img_fn}_righthand_mano_params.npy", right_mano_params)

            # Save visualization - cropped patch with mesh overlay (side by side)
            input_patch = batch["img"][0].cpu() * (DEFAULT_STD[:, None, None] / 255) + (DEFAULT_MEAN[:, None, None] / 255)
            input_patch = input_patch.permute(1, 2, 0).numpy()

            regression_img = renderer(
                out["pred_vertices"][0].detach().cpu().numpy(),
                out["pred_cam_t"][0].detach().cpu().numpy(),
                batch["img"][0],
                mesh_base_color=LIGHT_BLUE,
                scene_bg_color=(1, 1, 1),
            )

            final_img = np.concatenate([input_patch, regression_img], axis=1)
            cv2.imwrite(
                str(out_folder / f"{img_fn}_overlay.png"),
                255 * final_img[:, :, ::-1],
            )

    # Print completion with total time
    total_time = time.time() - start_time
    total_min, total_sec = divmod(int(total_time), 60)
    print(f"\n[INFO] HaMeR processing complete for {cam_images_path}")
    print(f"[INFO] Processed {total_images} images in {total_min}m {total_sec}s ({total_time/total_images:.2f}s/img)")


# =============================================================================
# TRIANGULATION
# =============================================================================
def triangulate_with_ransac(
    keypoints_list: list,
    intrinsics: list,
    extrinsics: list,
    ransac_iter: int = 500,
    reproj_threshold: float = 25.0
) -> tuple:
    """
    Triangulate 3D keypoints from multi-view 2D detections using RANSAC.
    
    Args:
        keypoints_list: List of (21, 2) arrays, one per camera
        intrinsics: List of 3x3 intrinsic matrices
        extrinsics: List of 4x4 T_world_from_camera matrices
        ransac_iter: Number of RANSAC iterations
        reproj_threshold: Pixel error threshold for inliers
    
    Returns:
        (kp3d, inlier_counts): 3D keypoints (21, 3) and inlier counts (21,)
    """
    from sklearn.utils import check_random_state

    # Build projection matrices: P = K @ T_cam_from_world[:3, :]
    projections = []
    for i, T_world_cam in enumerate(extrinsics):
        # T_cam_from_world = inverse of T_world_from_camera
        T_cam_world = np.linalg.inv(T_world_cam)
        # Projection matrix: K @ [R|t]
        P = intrinsics[i] @ T_cam_world[:3, :]
        projections.append(P)

    num_kps = keypoints_list[0].shape[0]  # 21 keypoints
    kp3d = np.zeros((num_kps, 3))
    inlier_counts = np.zeros(num_kps, dtype=int)

    for kp_id in range(num_kps):
        # Collect observations from all cameras
        observations = []
        for cam_idx in range(len(intrinsics)):
            x, y = keypoints_list[cam_idx][kp_id]
            if not np.isnan(x) and not np.isnan(y):
                observations.append((cam_idx, x, y))

        if len(observations) < 2:
            # Need at least 2 views
            kp3d[kp_id] = [np.nan, np.nan, np.nan]
            continue

        best_inliers = []
        best_point = None

        # RANSAC loop
        for _ in range(ransac_iter):
            # Randomly sample 2 views
            sample = check_random_state(None).choice(
                len(observations), size=min(2, len(observations)), replace=False
            )

            # Build linear system for triangulation
            A = []
            for idx in sample:
                cam_idx, x, y = observations[idx]
                P = projections[cam_idx]
                A.append(x * P[2] - P[0])
                A.append(y * P[2] - P[1])

            # Solve via SVD
            _, _, V = np.linalg.svd(np.array(A))
            point_homo = V[-1, :4]
            candidate = point_homo[:3] / point_homo[3]

            # Count inliers
            inliers = []
            for obs in observations:
                cam_idx, u, v = obs
                P = projections[cam_idx]
                proj = P @ np.append(candidate, 1)
                proj = proj[:2] / proj[2]
                error = np.linalg.norm(proj - [u, v])
                if error < reproj_threshold:
                    inliers.append(obs)

            if len(inliers) > len(best_inliers):
                best_inliers = inliers
                best_point = candidate

        # Refine with all inliers
        if best_point is not None and len(best_inliers) >= 2:
            A = []
            for obs in best_inliers:
                cam_idx, x, y = obs
                P = projections[cam_idx]
                A.append(y * P[2] - P[1])
                A.append(x * P[2] - P[0])

            _, _, V = np.linalg.svd(np.array(A))
            point_homo = V[-1, :4]
            kp3d[kp_id] = point_homo[:3] / point_homo[3]
            inlier_counts[kp_id] = len(best_inliers)
        else:
            kp3d[kp_id] = [np.nan, np.nan, np.nan]

    return kp3d, inlier_counts


def triangulate_3d_keypoints(data_path: Path, intrinsics: list, extrinsics: list):
    """
    Triangulate 3D keypoints from all frames.
    
    Args:
        data_path: Path to data folder (e.g., data/Jmanip1)
        intrinsics: List of intrinsic matrices
        extrinsics: List of extrinsic matrices
    """
    kp3d_list = []
    
    # Output directory
    output_dir = data_path / "traj"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get frame list from first camera
    cam1_processed = data_path / CAMERA_NAMES[CAMERA_IDS[0]] / "processed"
    frame_files = natsorted([
        f.stem.replace("_righthand_keypoints", "")
        for f in cam1_processed.glob("*_righthand_keypoints.npy")
    ])

    print(f"[INFO] Triangulating {len(frame_files)} frames...")

    for frame_idx in frame_files:
        keypoints_list = []

        # Load keypoints from all cameras
        for cam_id in CAMERA_IDS:
            cam_name = CAMERA_NAMES[cam_id]
            kp_path = data_path / cam_name / "processed" / f"{frame_idx}_righthand_keypoints.npy"
            
            try:
                keypoints = np.load(kp_path)
            except Exception:
                keypoints = np.full((21, 2), np.nan)
            
            keypoints_list.append(keypoints)

        # Triangulate
        kp3d, inlier_counts = triangulate_with_ransac(
            keypoints_list=keypoints_list,
            intrinsics=intrinsics,
            extrinsics=extrinsics,
        )
        kp3d_list.append(kp3d)

    # Save full 3D keypoints (21 points)
    kp3d_array = np.array(kp3d_list)
    output_path = output_dir / "righthand_3d_keypoints.npy"
    np.save(output_path, kp3d_array)
    print(f"[SAVED] Full 3D keypoints -> {output_path}")
    print(f"        Shape: {kp3d_array.shape} (frames, 21 keypoints, 3)")
    
    # Save simplified trajectory: wrist (palm root) + 5 fingertips
    # MANO keypoint indices:
    #   0: Wrist (palm root)
    #   4: Thumb tip
    #   8: Index finger tip
    #   12: Middle finger tip
    #   16: Ring finger tip
    #   20: Pinky tip
    KEY_INDICES = [0, 4, 8, 12, 16, 20]
    KEY_NAMES = ["wrist", "thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip"]
    
    simplified_traj = kp3d_array[:, KEY_INDICES, :]  # (N, 6, 3)
    simplified_path = output_dir / "hand_trajectory.npy"
    np.save(simplified_path, simplified_traj)
    print(f"[SAVED] Simplified trajectory -> {simplified_path}")
    print(f"        Shape: {simplified_traj.shape} (frames, 6 keypoints, 3)")
    print(f"        Keypoints: {KEY_NAMES}")

    return kp3d_array


# =============================================================================
# END EFFECTOR POSE COMPUTATION
# =============================================================================
def rmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert rotation matrix to quaternion (xyzw format).
    
    Returns identity quaternion [0, 0, 0, 1] if R is invalid.
    """
    import scipy.spatial.transform as transform
    
    # Check for NaN or invalid values
    if np.isnan(R).any() or np.isinf(R).any():
        return np.array([0.0, 0.0, 0.0, 1.0])  # Identity quaternion
    
    # Check if it's a valid rotation matrix (det should be ~1)
    det = np.linalg.det(R)
    if np.isnan(det) or abs(det) < 0.5:
        return np.array([0.0, 0.0, 0.0, 1.0])  # Identity quaternion
    
    try:
        r = transform.Rotation.from_matrix(R)
        return r.as_quat()  # xyzw
    except Exception:
        return np.array([0.0, 0.0, 0.0, 1.0])  # Identity quaternion


def exponential_moving_average(data: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    """Apply EMA smoothing, handling NaN values."""
    smoothed = np.zeros_like(data)
    
    # Find first valid value
    first_valid = 0
    for i in range(len(data)):
        if not np.isnan(data[i]):
            first_valid = i
            break
    
    smoothed[:first_valid+1] = data[first_valid] if not np.isnan(data[first_valid]) else 0.0
    
    for t in range(first_valid + 1, len(data)):
        if np.isnan(data[t]):
            smoothed[t] = smoothed[t - 1]  # Keep previous value
        else:
            smoothed[t] = alpha * data[t] + (1 - alpha) * smoothed[t - 1]
    return smoothed


def compute_eef_pose(data_path: Path, alpha: float = 0.1):
    """
    Compute end-effector pose and gripper action from 3D keypoints.
    
    Args:
        data_path: Path to data folder
        alpha: EMA smoothing factor
    """
    keypoints_path = data_path / "traj" / "righthand_3d_keypoints.npy"
    if not keypoints_path.exists():
        raise FileNotFoundError(f"3D keypoints not found: {keypoints_path}")

    keypoints_3d_list = np.load(keypoints_path)

    # Apply EMA smoothing
    smoothed_kps = np.zeros_like(keypoints_3d_list)
    for kp_idx in range(21):
        for coord in range(3):
            smoothed_kps[:, kp_idx, coord] = exponential_moving_average(
                keypoints_3d_list[:, kp_idx, coord], alpha
            )
    keypoints_3d_list = smoothed_kps

    eef_pose_list = []
    gripper_action_list = []

    valid_frames = 0
    invalid_frames = 0
    
    for frame_idx, keypoints_3d in enumerate(keypoints_3d_list):
        eef_pose = np.zeros(7)
        eef_pose[6] = 1.0  # Default to identity quaternion (w=1)

        # Check for NaN values in keypoints
        if np.isnan(keypoints_3d).any():
            # Use previous valid pose or identity
            if len(eef_pose_list) > 0:
                eef_pose = eef_pose_list[-1].copy()
            eef_pose_list.append(eef_pose)
            gripper_action_list.append(gripper_action_list[-1] if gripper_action_list else 0.5)
            invalid_frames += 1
            continue

        # Key points
        A = keypoints_3d[0]   # Wrist
        B = keypoints_3d[4]   # Thumb tip
        C = keypoints_3d[[8, 12, 16, 20]].mean(axis=0)  # Other fingertips average

        # Calculate orientation from hand geometry
        vec_BA = B - A
        vec_CA = C - A

        # Check for degenerate vectors
        norm_BA = np.linalg.norm(vec_BA)
        norm_CA = np.linalg.norm(vec_CA)
        if norm_BA < 1e-6 or norm_CA < 1e-6:
            if len(eef_pose_list) > 0:
                eef_pose = eef_pose_list[-1].copy()
            eef_pose_list.append(eef_pose)
            gripper_action_list.append(gripper_action_list[-1] if gripper_action_list else 0.5)
            invalid_frames += 1
            continue

        # Z axis: mean direction of fingers
        z_axis = vec_CA + vec_BA
        z_axis /= np.linalg.norm(z_axis) + 1e-8

        # X axis: perpendicular to finger plane
        x_axis = -np.cross(vec_CA, vec_BA)
        x_axis /= np.linalg.norm(x_axis) + 1e-8

        # Y axis: complete right-hand system
        y_axis = np.cross(z_axis, x_axis)

        ori_robot = np.column_stack((x_axis.squeeze(), y_axis.squeeze(), z_axis.squeeze()))
        quat = rmat_to_quat(ori_robot)

        eef_pose[:3] = keypoints_3d[0]  # Wrist position
        eef_pose[3:] = quat

        eef_pose_list.append(eef_pose)
        valid_frames += 1

        # Gripper width (thumb to other fingers)
        gripper_width = np.linalg.norm(B - C)
        gripper_width_norm = np.clip(gripper_width / MAX_GRIPPER_WIDTH, 0, 1)
        gripper_action = 1 - gripper_width_norm  # 0 = open, 1 = closed

        gripper_action_list.append(gripper_action)
    
    print(f"[INFO] EEF pose: {valid_frames} valid frames, {invalid_frames} invalid frames")

    eef_pose_list = np.array(eef_pose_list)
    gripper_action_list = np.array(gripper_action_list)

    # Save results
    save_path = data_path / "traj"
    np.save(save_path / "eef_pose.npy", eef_pose_list)
    np.save(save_path / "retarget_gripper_action.npy", gripper_action_list)

    print(f"[SAVED] EEF pose -> {save_path / 'eef_pose.npy'}")
    print(f"[SAVED] Gripper action -> {save_path / 'retarget_gripper_action.npy'}")


# =============================================================================
# MAIN
# =============================================================================
def parse_args():
    parser = argparse.ArgumentParser(description="HaMeR preprocessing for FPdata")
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Path to data folder (e.g., /path/to/data/Jmanip1)"
    )
    parser.add_argument(
        "--calib_path",
        type=str,
        default=None,
        help="Path to calibration folder. Defaults to record/cam_calib/"
    )
    parser.add_argument(
        "--skip_hamer",
        action="store_true",
        help="Skip HaMeR 2D reconstruction (use existing processed/ folders)"
    )
    parser.add_argument(
        "--skip_triangulation",
        action="store_true",
        help="Skip 3D triangulation"
    )
    parser.add_argument(
        "--skip_eef",
        action="store_true",
        help="Skip EEF pose computation"
    )
    parser.add_argument(
        "--ema_alpha",
        type=float,
        default=0.1,
        help="EMA smoothing factor for 3D keypoints"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    
    data_path = Path(args.data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Data path not found: {data_path}")

    calib_path = Path(args.calib_path) if args.calib_path else CALIBRATION_PATH
    if not calib_path.exists():
        raise FileNotFoundError(f"Calibration path not found: {calib_path}")

    print("=" * 60)
    print("HAMER PREPROCESSING PIPELINE")
    print("=" * 60)
    print(f"Data path: {data_path}")
    print(f"Calibration path: {calib_path}")
    print()

    # Load calibration
    intrinsics = load_intrinsics(calib_path, CAMERA_IDS)
    extrinsics = load_extrinsics(calib_path, CAMERA_IDS)

    # Step 1: HaMeR 2D reconstruction
    if not args.skip_hamer:
        print("\n[STEP 1] Running HaMeR 2D reconstruction...")
        for cam_id in CAMERA_IDS:
            cam_name = CAMERA_NAMES[cam_id]
            rgb_path = data_path / cam_name / "rgb"
            out_path = data_path / cam_name / "processed"
            
            if not rgb_path.exists():
                print(f"[WARN] RGB folder not found: {rgb_path}")
                continue
            
            print(f"\n--- Processing {cam_name} (cam{cam_id}) ---")
            run_hamer_reconstruction(rgb_path, out_path)
    else:
        print("\n[STEP 1] Skipping HaMeR (--skip_hamer)")

    # Step 2: Triangulation
    if not args.skip_triangulation:
        print("\n[STEP 2] Triangulating 3D keypoints...")
        triangulate_3d_keypoints(data_path, intrinsics, extrinsics)
    else:
        print("\n[STEP 2] Skipping triangulation (--skip_triangulation)")

    # Step 3: EEF pose computation
    if not args.skip_eef:
        print("\n[STEP 3] Computing EEF pose and gripper action...")
        compute_eef_pose(data_path, alpha=args.ema_alpha)
    else:
        print("\n[STEP 3] Skipping EEF computation (--skip_eef)")

    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE")
    print("=" * 60)
    print(f"\nOutput files in: {data_path / 'traj'}")


if __name__ == "__main__":
    main()
