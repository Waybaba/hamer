#!/usr/bin/env python3
"""
Generate HaMeR visualization videos from processed data.

This script creates videos showing:
1. HaMeR hand mesh overlays from each camera
2. 3D trajectory visualization in matplotlib

Usage:
    python save_video_processed.py --data_path /path/to/data/Jmanip1
    
    # Process multiple recordings:
    python save_video_processed.py --data_root /path/to/data --names Jmanip1 Jmanip2

Output:
    data/Jmanip1/traj/
        hamer_zed.mp4           - ZED camera HaMeR overlay video
        hamer_realsense.mp4     - RealSense camera HaMeR overlay video
        hamer_combined.mp4      - Side-by-side comparison
        trajectory_3d.mp4       - 3D matplotlib animation of hand trajectory
"""

import os
import cv2
import argparse
import numpy as np
from pathlib import Path
from natsort import natsorted
import tempfile
import shutil

# Try to import matplotlib for 3D visualization
try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend for video generation
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    from matplotlib.animation import FuncAnimation, FFMpegWriter
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("[WARN] matplotlib not available, skipping 3D trajectory video")


# Camera configuration (must match preprocess.py)
CAMERA_IDS = [1, 2]
CAMERA_NAMES = {1: "zed", 2: "realsense"}


def create_hamer_video(data_path: Path, cam_name: str, fps: int = 15):
    """
    Create video from HaMeR processed images for a single camera.
    
    Args:
        data_path: Path to data folder
        cam_name: Camera name ("zed" or "realsense")
        fps: Output video frame rate
    
    Returns:
        Path to output video, or None if failed
    """
    processed_folder = data_path / cam_name / "processed"
    output_video = data_path / "traj" / f"hamer_{cam_name}.mp4"
    
    if not processed_folder.exists():
        print(f"[WARN] Processed folder not found: {processed_folder}")
        return None

    # Get all overlay visualization images (right hand only)
    images = list(processed_folder.glob("*_overlay.png")) + list(processed_folder.glob("*_overlay.jpg"))
    
    if not images:
        # Fall back to older format with person ID
        images = list(processed_folder.glob("*_0.png")) + list(processed_folder.glob("*_0.jpg"))
    
    images = natsorted([str(p) for p in images])
    
    if not images:
        print(f"[WARN] No processed images found in {processed_folder}")
        return None

    # Read first image to get dimensions
    first_image = cv2.imread(images[0])
    if first_image is None:
        print(f"[ERROR] Failed to read {images[0]}")
        return None
    
    height, width = first_image.shape[:2]
    
    # Create video writer
    output_video.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_video), fourcc, fps, (width, height))

    for img_path in images:
        frame = cv2.imread(img_path)
        if frame is not None:
            out.write(frame)

    out.release()
    print(f"[SAVED] {cam_name} video -> {output_video} ({len(images)} frames)")
    return output_video


def create_combined_video(data_path: Path, fps: int = 15):
    """
    Create side-by-side video combining both cameras.
    
    Args:
        data_path: Path to data folder
        fps: Output video frame rate
    """
    traj_folder = data_path / "traj"
    
    # Get individual camera videos or create them
    zed_video = traj_folder / "hamer_zed.mp4"
    rs_video = traj_folder / "hamer_realsense.mp4"
    
    if not zed_video.exists():
        create_hamer_video(data_path, "zed", fps)
    if not rs_video.exists():
        create_hamer_video(data_path, "realsense", fps)
    
    if not zed_video.exists() or not rs_video.exists():
        print("[WARN] Cannot create combined video - missing camera videos")
        return None
    
    # Open video captures
    cap_zed = cv2.VideoCapture(str(zed_video))
    cap_rs = cv2.VideoCapture(str(rs_video))
    
    if not cap_zed.isOpened() or not cap_rs.isOpened():
        print("[ERROR] Failed to open camera videos")
        return None
    
    # Get video properties
    w_zed = int(cap_zed.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_zed = int(cap_zed.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w_rs = int(cap_rs.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_rs = int(cap_rs.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Use max height and resize to match
    max_h = max(h_zed, h_rs)
    
    # Scale widths proportionally
    if h_zed != max_h:
        scale = max_h / h_zed
        w_zed_new = int(w_zed * scale)
    else:
        w_zed_new = w_zed
    
    if h_rs != max_h:
        scale = max_h / h_rs
        w_rs_new = int(w_rs * scale)
    else:
        w_rs_new = w_rs
    
    output_video = traj_folder / "hamer_combined.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_video), fourcc, fps, (w_zed_new + w_rs_new, max_h))
    
    frame_count = 0
    while True:
        ret_zed, frame_zed = cap_zed.read()
        ret_rs, frame_rs = cap_rs.read()
        
        if not ret_zed and not ret_rs:
            break
        
        # Handle mismatched frame counts
        if not ret_zed:
            frame_zed = np.zeros((max_h, w_zed_new, 3), dtype=np.uint8)
        else:
            if frame_zed.shape[0] != max_h or frame_zed.shape[1] != w_zed_new:
                frame_zed = cv2.resize(frame_zed, (w_zed_new, max_h))
        
        if not ret_rs:
            frame_rs = np.zeros((max_h, w_rs_new, 3), dtype=np.uint8)
        else:
            if frame_rs.shape[0] != max_h or frame_rs.shape[1] != w_rs_new:
                frame_rs = cv2.resize(frame_rs, (w_rs_new, max_h))
        
        # Add labels
        cv2.putText(frame_zed, "ZED (cam1)", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(frame_rs, "RealSense (cam2)", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        combined = np.hstack([frame_zed, frame_rs])
        out.write(combined)
        frame_count += 1
    
    cap_zed.release()
    cap_rs.release()
    out.release()
    
    print(f"[SAVED] Combined video -> {output_video} ({frame_count} frames)")
    return output_video


def create_trajectory_video(data_path: Path, fps: int = 15, calib_path: Path = None):
    """
    Create video showing 3D hand trajectory overlay on ZED camera.
    
    Shows wrist and all 5 fingertips with different colors.
    
    Args:
        data_path: Path to data folder
        fps: Output video frame rate
        calib_path: Path to calibration folder (intrinsics/extrinsics)
    """
    traj_folder = data_path / "traj"
    
    # Load hand trajectory (wrist + 5 fingertips = 6 points)
    traj_path = traj_folder / "hand_trajectory.npy"
    if not traj_path.exists():
        print(f"[WARN] Hand trajectory not found: {traj_path}")
        return None
    
    hand_traj = np.load(traj_path)  # Shape: (N, 6, 3) - wrist + 5 fingertips
    
    # Default calibration path
    if calib_path is None:
        calib_path = Path(__file__).parent.parent / "cam_calib"
    
    # Load ZED calibration (cam1)
    K_path = calib_path / "cam1_intrinsics.npy"
    T_path = calib_path / "cam1_extrinsics.npy"
    
    if not K_path.exists() or not T_path.exists():
        print(f"[WARN] ZED calibration not found")
        return None
    
    K = np.load(K_path)
    T_world_cam = np.load(T_path)
    T_cam_world = np.linalg.inv(T_world_cam)
    P = K @ T_cam_world[:3, :]  # 3x4 projection matrix
    
    # Load ZED RGB images
    zed_folder = data_path / "zed" / "rgb"
    
    if not zed_folder.exists():
        print(f"[WARN] ZED RGB folder not found")
        return None
    
    zed_files = natsorted(list(zed_folder.glob("*.png")) + list(zed_folder.glob("*.jpg")))
    
    if len(zed_files) == 0:
        print(f"[WARN] No ZED RGB images found")
        return None
    
    # Get image dimensions
    zed_img = cv2.imread(str(zed_files[0]))
    height, width = zed_img.shape[:2]
    
    output_video = traj_folder / "trajectory_overlay.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_video), fourcc, fps, (width, height))
    
    # Keypoint colors (BGR): wrist=green, thumb=red, index=orange, middle=yellow, ring=cyan, pinky=magenta
    KP_COLORS = [
        (0, 255, 0),     # Wrist - green
        (0, 0, 255),     # Thumb - red
        (0, 165, 255),   # Index - orange
        (0, 255, 255),   # Middle - yellow
        (255, 255, 0),   # Ring - cyan
        (255, 0, 255),   # Pinky - magenta
    ]
    KP_NAMES = ["Wrist", "Thumb", "Index", "Middle", "Ring", "Pinky"]
    
    def project_3d_to_2d(point_3d):
        """Project 3D world point to 2D image coordinates."""
        if np.any(np.isnan(point_3d)):
            return None
        point_homo = np.append(point_3d, 1.0)
        p = P @ point_homo
        if abs(p[2]) < 1e-6 or p[2] < 0:
            return None
        u, v = p[0] / p[2], p[1] / p[2]
        # Allow points slightly outside for trajectory continuity
        if u < -50 or u >= width + 50 or v < -50 or v >= height + 50:
            return None
        return (int(u), int(v))
    
    # Track wrist trajectory history
    wrist_history = []
    
    n_frames = min(len(zed_files), len(hand_traj))
    
    for i in range(n_frames):
        frame = cv2.imread(str(zed_files[i]))
        
        if frame is None:
            continue
        
        kp = hand_traj[i]  # (6, 3) - wrist + 5 fingertips
        wrist = kp[0]
        
        if not np.any(np.isnan(wrist)):
            wrist_history.append(wrist.copy())
        
        # Draw wrist trajectory trail (last 30 positions)
        trail = wrist_history[-30:]
        for j in range(1, len(trail)):
            p1 = project_3d_to_2d(trail[j-1])
            p2 = project_3d_to_2d(trail[j])
            
            if p1 is not None and p2 is not None:
                # Color gradient from blue (old) to green (new)
                color_t = j / len(trail)
                color = (int(255 * (1 - color_t)), int(255 * color_t), 0)
                cv2.line(frame, p1, p2, color, 2)
        
        # Draw all 6 keypoints (wrist + 5 fingertips)
        for kp_idx in range(6):
            pt = kp[kp_idx]
            proj = project_3d_to_2d(pt)
            if proj is not None:
                cv2.circle(frame, proj, 6, KP_COLORS[kp_idx], -1)
                cv2.circle(frame, proj, 6, (0, 0, 0), 1)  # Black outline
        
        # Add camera label
        cv2.putText(frame, "ZED + Hand Trajectory", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Add legend
        for kp_idx, (color, name) in enumerate(zip(KP_COLORS, KP_NAMES)):
            y = 60 + kp_idx * 25
            cv2.circle(frame, (20, y), 8, color, -1)
            cv2.putText(frame, name, (35, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
                out.write(frame)

            out.release()
    print(f"[SAVED] Trajectory overlay video -> {output_video}")
    return output_video


def create_3d_trajectory_video(data_path: Path, fps: int = 15):
    """
    Create 3D matplotlib animation of hand trajectory.
    
    Shows wrist (palm root) and 5 fingertips moving in 3D space.
    
    Args:
        data_path: Path to data folder
        fps: Output video frame rate
    """
    if not HAS_MATPLOTLIB:
        print("[WARN] matplotlib not available, skipping 3D trajectory video")
        return None
    
    traj_folder = data_path / "traj"
    
    # Try to load simplified trajectory first, fall back to full keypoints
    simplified_path = traj_folder / "hand_trajectory.npy"
    full_path = traj_folder / "righthand_3d_keypoints.npy"
    
    if simplified_path.exists():
        trajectory = np.load(simplified_path)  # (N, 6, 3)
        keypoint_names = ["Wrist", "Thumb", "Index", "Middle", "Ring", "Pinky"]
    elif full_path.exists():
        full_kp = np.load(full_path)
        # Extract key points: wrist + fingertips
        trajectory = full_kp[:, [0, 4, 8, 12, 16, 20], :]
        keypoint_names = ["Wrist", "Thumb", "Index", "Middle", "Ring", "Pinky"]
    else:
        print(f"[WARN] No trajectory data found in {traj_folder}")
        return None
    
    n_frames = trajectory.shape[0]
    print(f"[INFO] Creating 3D trajectory video ({n_frames} frames)...")
    
    # Filter out NaN frames for axis limits
    valid_mask = ~np.any(np.isnan(trajectory), axis=(1, 2))
    valid_traj = trajectory[valid_mask]
    
    if len(valid_traj) == 0:
        print("[WARN] No valid trajectory data")
        return None
    
    # Compute axis limits with padding
    all_points = valid_traj.reshape(-1, 3)
    x_min, x_max = all_points[:, 0].min(), all_points[:, 0].max()
    y_min, y_max = all_points[:, 1].min(), all_points[:, 1].max()
    z_min, z_max = all_points[:, 2].min(), all_points[:, 2].max()
    
    padding = 0.1
    x_range = x_max - x_min + 2 * padding
    y_range = y_max - y_min + 2 * padding
    z_range = z_max - z_min + 2 * padding
    max_range = max(x_range, y_range, z_range)
    
    x_mid, y_mid, z_mid = (x_min + x_max) / 2, (y_min + y_max) / 2, (z_min + z_max) / 2
    
    # Colors for each keypoint
    colors = ['green', 'red', 'blue', 'orange', 'purple', 'cyan']
    
    # Create figure
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Store trajectory history for trails
    trail_length = 30
    trails = {i: [] for i in range(6)}
    
    # Initialize plot elements
    scatter_plots = []
    trail_plots = []
    for i in range(6):
        # Current position scatter
        sc = ax.scatter([], [], [], c=colors[i], s=100, label=keypoint_names[i], depthshade=True)
        scatter_plots.append(sc)
        # Trail line
        line, = ax.plot([], [], [], c=colors[i], alpha=0.5, linewidth=2)
        trail_plots.append(line)
    
    # Hand skeleton connections (wrist to fingertips)
    skeleton_lines = []
    for i in range(1, 6):  # Connect wrist (0) to each fingertip
        # Use same color as fingertip for better visibility
        line, = ax.plot([], [], [], c=colors[i], alpha=0.7, linewidth=2)
        skeleton_lines.append(line)
    
    # Frame text
    frame_text = ax.text2D(0.02, 0.98, '', transform=ax.transAxes, fontsize=12)
    
    def init():
        ax.set_xlim(x_mid - max_range/2, x_mid + max_range/2)
        ax.set_ylim(y_mid - max_range/2, y_mid + max_range/2)
        ax.set_zlim(z_mid - max_range/2, z_mid + max_range/2)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title('Hand Trajectory in World Coordinates')
        ax.legend(loc='upper left')
        return scatter_plots + trail_plots + skeleton_lines + [frame_text]
    
    def update(frame):
        kp = trajectory[frame]  # (6, 3)
        
        for i in range(6):
            if not np.any(np.isnan(kp[i])):
                # Update trail
                trails[i].append(kp[i].copy())
                if len(trails[i]) > trail_length:
                    trails[i].pop(0)
                
                # Update scatter
                scatter_plots[i]._offsets3d = ([kp[i, 0]], [kp[i, 1]], [kp[i, 2]])
                
                # Update trail line
                if len(trails[i]) > 1:
                    trail_arr = np.array(trails[i])
                    trail_plots[i].set_data(trail_arr[:, 0], trail_arr[:, 1])
                    trail_plots[i].set_3d_properties(trail_arr[:, 2])
        
        # Update skeleton (wrist to fingertips)
        wrist = kp[0]
        if not np.any(np.isnan(wrist)):
            for i in range(1, 6):
                fingertip = kp[i]
                if not np.any(np.isnan(fingertip)):
                    skeleton_lines[i-1].set_data([wrist[0], fingertip[0]], 
                                                  [wrist[1], fingertip[1]])
                    skeleton_lines[i-1].set_3d_properties([wrist[2], fingertip[2]])
        
        frame_text.set_text(f'Frame: {frame}/{n_frames}')
        
        return scatter_plots + trail_plots + skeleton_lines + [frame_text]
    
    # Create animation
    anim = FuncAnimation(fig, update, frames=n_frames, init_func=init, 
                        blit=False, interval=1000/fps)
    
    # Save video
    output_video = traj_folder / "trajectory_3d.mp4"
    
    try:
        # Try FFMpegWriter first
        writer = FFMpegWriter(fps=fps, metadata=dict(artist='FPdata'), bitrate=1800)
        anim.save(str(output_video), writer=writer)
        print(f"[SAVED] 3D trajectory video -> {output_video}")
    except Exception as e:
        print(f"[WARN] FFMpeg not available, trying alternative method: {e}")
        try:
            # Fallback: save frames and combine with cv2
            temp_dir = Path(tempfile.mkdtemp())
            for frame_idx in range(n_frames):
                update(frame_idx)
                frame_path = temp_dir / f"{frame_idx:06d}.png"
                fig.savefig(str(frame_path), dpi=100, bbox_inches='tight')
            
            # Combine frames with cv2
            frame_files = natsorted(list(temp_dir.glob("*.png")))
            if frame_files:
                first_img = cv2.imread(str(frame_files[0]))
                h, w = first_img.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                out = cv2.VideoWriter(str(output_video), fourcc, fps, (w, h))
                for fp in frame_files:
                    img = cv2.imread(str(fp))
                    out.write(img)
                out.release()
                print(f"[SAVED] 3D trajectory video -> {output_video}")
            
            # Cleanup
            shutil.rmtree(temp_dir)
        except Exception as e2:
            print(f"[ERROR] Failed to create 3D trajectory video: {e2}")
            return None
    
    plt.close(fig)
    return output_video


def process_recording(data_path: Path, fps: int = 15, calib_path: Path = None):
    """
    Process a single recording.
    
    Args:
        data_path: Path to data folder
        fps: Video frame rate
        calib_path: Path to calibration folder (optional)
    """
    print(f"\n{'='*60}")
    print(f"Processing: {data_path.name}")
    print(f"{'='*60}")
    
    # Create individual camera videos
    for cam_id in CAMERA_IDS:
        cam_name = CAMERA_NAMES[cam_id]
        create_hamer_video(data_path, cam_name, fps)
    
    # Create combined video
    create_combined_video(data_path, fps)
    
    # Create trajectory overlay video (uses camera calibration for projection)
    if calib_path is None:
        calib_path = Path(__file__).parent.parent / "cam_calib"
    create_trajectory_video(data_path, fps, calib_path)
    
    # Create 3D matplotlib trajectory video
    create_3d_trajectory_video(data_path, fps)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate HaMeR visualization videos")
    parser.add_argument(
        "--data_path",
        type=str,
        default=None,
        help="Path to single data folder (e.g., /path/to/data/Jmanip1)"
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default=None,
        help="Path to data root folder (e.g., /path/to/data)"
    )
    parser.add_argument(
        "--names",
        nargs="+",
        type=str,
        default=None,
        help="List of recording names to process (used with --data_root)"
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=15,
        help="Output video frame rate"
    )
    parser.add_argument(
        "--calib_path",
        type=str,
        default=None,
        help="Path to calibration folder (with cam1_intrinsics.npy, etc.)"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Parse calibration path
    calib_path = Path(args.calib_path) if args.calib_path else None
    
    if args.data_path:
        # Process single recording
        data_path = Path(args.data_path)
        if not data_path.exists():
            raise FileNotFoundError(f"Data path not found: {data_path}")
        process_recording(data_path, args.fps, calib_path)
    
    elif args.data_root and args.names:
        # Process multiple recordings
        data_root = Path(args.data_root)
        for name in args.names:
            data_path = data_root / name
            if data_path.exists():
                process_recording(data_path, args.fps, calib_path)
            else:
                print(f"[WARN] Recording not found: {data_path}")
    
    elif args.data_root:
        # Process all recordings in data root
        data_root = Path(args.data_root)
        recordings = [d for d in data_root.iterdir() if d.is_dir()]
        for data_path in natsorted(recordings, key=lambda x: x.name):
            # Only process if it has the expected structure
            if (data_path / "zed" / "rgb").exists() or (data_path / "realsense" / "rgb").exists():
                process_recording(data_path, args.fps, calib_path)
    
    else:
        print("Please provide either --data_path or --data_root")
        print("Examples:")
        print("  python save_video_processed.py --data_path /path/to/data/Jmanip1")
        print("  python save_video_processed.py --data_root /path/to/data --names Jmanip1 Jmanip2")


if __name__ == "__main__":
    main()
