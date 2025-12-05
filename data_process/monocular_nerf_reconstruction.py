"""
Reconstruct per-frame 3D geometry from a monocular NeRF-style dataset that
provides depth maps, binary masks, and ``poses_bounds.npy`` camera metadata.

The script supports exporting either raw point clouds or Gaussian splats (with
spherical harmonic color features) suitable for 3D Gaussian Splatting
pipelines.

Example usage:
    python data_process/monocular_nerf_reconstruction.py \
        --dataset_dir /path/to/scene \
        --depth_dir depth \
        --mask_dir masks \
        --output_dir recon_pcd \
        --output_format gaussian

The script loads each depth/mask pair in sorted order, backprojects depth pixels
into 3D using intrinsics from ``poses_bounds.npy`` (same convention as LLFF),
applies an inverted mask (pixels with 0 become valid), transforms points to
world space with the corresponding camera pose, and saves either point clouds
or Gaussian ``.ply`` files for each frame.
"""

import os
from argparse import ArgumentParser
from types import SimpleNamespace
from typing import List, Tuple

import cv2
import numpy as np
import open3d as o3d
import torch

from gaussian_splatting.arguments import ModelParams, OptimizationParams, PipelineParams
from gaussian_splatting.scene.gaussian_model import GaussianModel
from gaussian_splatting.utils.general_utils import safe_state
from gaussian_splatting.utils.sh_utils import RGB2SH
from gs_train import training


def parse_args() -> SimpleNamespace:
    parser = ArgumentParser(
        description="Reconstruct per-frame 3D data (point clouds or Gaussians) from monocular NeRF inputs",
    )
    parser.add_argument(
        "--dataset_dir",
        required=True,
        help="Root directory containing depth, mask folders, and poses_bounds.npy",
    )
    parser.add_argument(
        "--depth_dir",
        default="depth",
        help="Subdirectory (inside dataset_dir) with depth maps (.npy or images)",
    )
    parser.add_argument(
        "--mask_dir",
        default="masks",
        help="Subdirectory (inside dataset_dir) with binary masks",
    )
    parser.add_argument(
        "--poses_file",
        default="poses_bounds.npy",
        help="Path to poses_bounds.npy (absolute or relative to dataset_dir)",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Directory to store reconstructed point clouds (defaults to dataset_dir/reconstruction)",
    )
    parser.add_argument(
        "--depth_scale",
        type=float,
        default=1.0,
        help="Scale factor applied to depth values (e.g., convert millimeters to meters)",
    )
    parser.add_argument(
        "--color_dir",
        default=None,
        help="Optional subdirectory with RGB images for coloring the point clouds",
    )
    parser.add_argument(
        "--output_format",
        choices=["pointcloud", "gaussian", "both"],
        default="gaussian",
        help="Choose whether to export point clouds, Gaussian splats, or both",
    )
    parser.add_argument(
        "--gaussian_sh_degree",
        type=int,
        default=3,
        help="Spherical harmonic degree for Gaussian color (default matches gs_train)",
    )
    parser.add_argument(
        "--gaussian_opacity",
        type=float,
        default=0.1,
        help="Base opacity (before inverse sigmoid) assigned to each Gaussian",
    )
    parser.add_argument(
        "--gaussian_scale",
        type=float,
        default=1e-3,
        help="Fixed isotropic scale (meters) assigned to each Gaussian (no KNN needed)",
    )
    parser.add_argument(
        "--train_gaussians",
        action="store_true",
        help="Run depth-supervised Gaussian training after reconstruction",
    )
    parser.add_argument(
        "--train_iterations",
        type=int,
        default=30000,
        help="Number of training iterations (matches gs_train default)",
    )
    parser.add_argument(
        "--train_output_dir",
        type=str,
        default=None,
        help="Directory to store trained Gaussian checkpoints (defaults to dataset_dir/gaussian_training)",
    )
    parser.add_argument(
        "--lambda_depth",
        type=float,
        default=0.1,
        help="Weight for supervised depth loss during training",
    )
    parser.add_argument(
        "--depth_l1_weight_init",
        type=float,
        default=1.0,
        help="Initial depth L1 weight (decays exponentially like gs_train)",
    )
    parser.add_argument(
        "--depth_l1_weight_final",
        type=float,
        default=0.01,
        help="Final depth L1 weight (decays exponentially like gs_train)",
    )
    parser.add_argument(
        "--disable_viewer",
        action="store_true",
        help="Disable the interactive viewer during training",
    )
    return parser.parse_args()


def load_poses_bounds(path: str) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]:
    poses_bounds = np.load(path)
    poses = poses_bounds[:, :15].reshape(-1, 3, 5)
    bounds = poses_bounds[:, -2:]
    h, w, f = poses[0, :, 4]
    return poses[:, :, :4], bounds, (float(h), float(w), float(f))


def build_intrinsic(height: float, width: float, focal: float) -> np.ndarray:
    return np.array(
        [[focal, 0.0, width * 0.5], [0.0, focal, height * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def depth_to_points(depth: np.ndarray, intrinsic: np.ndarray) -> np.ndarray:
    height, width = depth.shape
    grid_y, grid_x = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    pixels = np.stack([grid_x, grid_y, np.ones_like(grid_x)], axis=-1).reshape(-1, 3)
    depths = depth.reshape(-1, 1)
    rays = pixels * depths
    points_cam = rays @ np.linalg.inv(intrinsic).T
    return points_cam


def load_depth(depth_path: str, scale: float) -> np.ndarray:
    if depth_path.endswith(".npy"):
        depth = np.load(depth_path)
    else:
        depth_img = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        if depth_img is None:
            raise FileNotFoundError(f"Unable to read depth map at {depth_path}")
        depth = depth_img.astype(np.float32)
    return depth.astype(np.float32) * scale


def load_mask(mask_path: str) -> np.ndarray:
    mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask_img is None:
        raise FileNotFoundError(f"Unable to read mask at {mask_path}")
    mask = mask_img > 0
    return np.logical_not(mask)


def load_color(color_path: str, target_shape: Tuple[int, int]) -> np.ndarray:
    color = cv2.imread(color_path, cv2.IMREAD_COLOR)
    if color is None:
        raise FileNotFoundError(f"Unable to read color image at {color_path}")
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    if color.shape[:2] != target_shape:
        color = cv2.resize(color, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_AREA)
    return color.reshape(-1, 3)


def build_gaussian_model(
    points: np.ndarray,
    colors: np.ndarray,
    sh_degree: int,
    opacity: float,
    scale: float,
) -> GaussianModel:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gaussians = GaussianModel(sh_degree)

    xyz = torch.from_numpy(points.astype(np.float32)).to(device)
    sh_count = (sh_degree + 1) ** 2

    colors = np.clip(colors.astype(np.float32), 0.0, 1.0)
    colors_tensor = torch.from_numpy(colors).to(device)

    features = torch.zeros((xyz.shape[0], 3, sh_count), dtype=torch.float32, device=device)
    features[:, :, 0] = RGB2SH(colors_tensor)

    if xyz.shape[0] > 0:
        scales = torch.full((xyz.shape[0], 3), scale, dtype=torch.float32, device=device)
        scales = torch.log(scales)
    else:
        scales = torch.empty((0, 3), device=device)

    rotations = torch.zeros((xyz.shape[0], 4), dtype=torch.float32, device=device)
    rotations[:, 0] = 1.0

    opacity_tensor = torch.full((xyz.shape[0], 1), opacity, dtype=torch.float32, device=device)
    opacity_tensor = gaussians.inverse_opacity_activation(opacity_tensor)

    gaussians._xyz = xyz.cpu()
    gaussians._features_dc = features[:, :, :1].transpose(1, 2).contiguous().cpu()
    gaussians._features_rest = features[:, :, 1:].transpose(1, 2).contiguous().cpu()
    gaussians._scaling = scales.cpu()
    gaussians._rotation = rotations.cpu()
    gaussians._opacity = opacity_tensor.cpu()

    gaussians.max_radii2D = torch.zeros((xyz.shape[0]), dtype=torch.float32)
    gaussians.xyz_gradient_accum = torch.zeros((xyz.shape[0], 1), dtype=torch.float32)
    gaussians.denom = torch.zeros((xyz.shape[0], 1), dtype=torch.float32)
    gaussians.active_sh_degree = sh_degree
    gaussians.spatial_lr_scale = 0.0
    gaussians.optimizer = SimpleNamespace(state_dict=lambda: {})
    gaussians.percent_dense = 0
    gaussians.exposure_mapping = {}
    gaussians.pretrained_exposures = None
    gaussians._exposure = torch.eye(3, 4, dtype=torch.float32).unsqueeze(0)

    return gaussians


def ensure_output_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def sorted_files(folder: str) -> List[str]:
    entries = [f for f in os.listdir(folder) if not f.startswith(".")]
    return sorted(entries)


def run_depth_supervised_training(args) -> None:
    """Kick off gs_train with depth supervision using the current dataset."""

    parser = ArgumentParser(description="Depth-supervised Gaussian training")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--ip", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6009)
    parser.add_argument("--debug_from", type=int, default=-1)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[args.train_iterations])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[args.train_iterations])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--disable_viewer", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)

    model_path = args.train_output_dir or os.path.join(args.dataset_dir, "gaussian_training")
    image_folder = args.color_dir if args.color_dir is not None else "images"

    cli_args = [
        f"--source_path={args.dataset_dir}",
        f"--model_path={model_path}",
        f"--depths={args.depth_dir}",
        f"--images={image_folder}",
        f"--iterations={args.train_iterations}",
        f"--depth_l1_weight_init={args.depth_l1_weight_init}",
        f"--depth_l1_weight_final={args.depth_l1_weight_final}",
        f"--lambda_depth={args.lambda_depth}",
        "--use_masks",
    ]

    if args.disable_viewer:
        cli_args.append("--disable_viewer")
        cli_args.append("--quiet")

    parsed = parser.parse_args(cli_args)
    parsed.save_iterations.append(parsed.iterations)

    safe_state(parsed.quiet)

    if not parsed.disable_viewer:
        from gaussian_splatting.gaussian_renderer import network_gui

        network_gui.init(parsed.ip, parsed.port)

    training(
        lp.extract(parsed),
        op.extract(parsed),
        pp.extract(parsed),
        parsed.test_iterations,
        parsed.save_iterations,
        parsed.checkpoint_iterations,
        parsed.start_checkpoint,
        parsed.debug_from,
    )


def main() -> None:
    args = parse_args()

    poses_path = args.poses_file
    if not os.path.isabs(poses_path):
        poses_path = os.path.join(args.dataset_dir, poses_path)

    poses, _, hwf = load_poses_bounds(poses_path)
    height, width, focal = hwf
    intrinsic = build_intrinsic(height, width, focal)

    depth_folder = os.path.join(args.dataset_dir, args.depth_dir)
    mask_folder = os.path.join(args.dataset_dir, args.mask_dir)
    color_folder = None
    if args.color_dir is not None:
        color_folder = os.path.join(args.dataset_dir, args.color_dir)

    output_dir = args.output_dir or os.path.join(args.dataset_dir, "reconstruction")
    ensure_output_dir(output_dir)

    depth_files = sorted_files(depth_folder)
    mask_files = sorted_files(mask_folder)
    if len(depth_files) != len(mask_files):
        raise ValueError(
            f"Depth/mask count mismatch: {len(depth_files)} depth maps vs {len(mask_files)} masks"
        )
    if len(depth_files) != poses.shape[0]:
        raise ValueError(
            f"Pose count ({poses.shape[0]}) does not match frame count ({len(depth_files)})"
        )

    for idx, (depth_name, mask_name) in enumerate(zip(depth_files, mask_files)):
        depth_path = os.path.join(depth_folder, depth_name)
        mask_path = os.path.join(mask_folder, mask_name)

        depth = load_depth(depth_path, args.depth_scale)
        mask = load_mask(mask_path)

        points_cam = depth_to_points(depth, intrinsic)
        valid_mask = np.logical_and(mask.reshape(-1), depth.reshape(-1) > 0)

        if not np.any(valid_mask):
            print(f"Frame {idx} skipped: mask removed all depth pixels")
            continue

        cam2world = poses[idx]
        homogeneous = np.concatenate(
            [points_cam[valid_mask], np.ones((valid_mask.sum(), 1), dtype=np.float32)], axis=1
        )
        points_world = (cam2world @ homogeneous.T).T[:, :3]

        colors_flat = None
        if color_folder is not None:
            color_path = os.path.join(color_folder, os.path.splitext(depth_name)[0] + ".png")
            colors = load_color(color_path, depth.shape)
            colors_flat = colors[valid_mask]
        else:
            colors_flat = np.full((valid_mask.sum(), 3), 0.5, dtype=np.float32)

        if args.output_format in {"pointcloud", "both"}:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points_world)
            pcd.colors = o3d.utility.Vector3dVector(colors_flat)
            output_path = os.path.join(output_dir, f"frame_{idx:04d}.ply")
            o3d.io.write_point_cloud(output_path, pcd)
            print(f"Saved {output_path} with {len(points_world)} points")

        if args.output_format in {"gaussian", "both"}:
            gaussians = build_gaussian_model(
                points_world,
                colors_flat,
                sh_degree=args.gaussian_sh_degree,
                opacity=args.gaussian_opacity,
                scale=args.gaussian_scale,
            )
            gaussian_path = os.path.join(output_dir, f"frame_{idx:04d}_gaussian.ply")
            gaussians.save_ply(gaussian_path)
            print(
                f"Saved Gaussian reconstruction {gaussian_path} with {points_world.shape[0]} splats"
            )

    if args.train_gaussians:
        run_depth_supervised_training(args)


if __name__ == "__main__":
    main()
