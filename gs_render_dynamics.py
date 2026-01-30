#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
from gaussian_splatting.scene import Scene
import os
from tqdm import tqdm
from os import makedirs
from gaussian_splatting.gaussian_renderer import render
import torchvision
from gaussian_splatting.utils.general_utils import safe_state
from argparse import ArgumentParser
from gaussian_splatting.arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_splatting.gaussian_renderer import GaussianModel

try:
    from diff_gaussian_rasterization import SparseGaussianAdam

    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False

import numpy as np
from kornia import create_meshgrid
import copy
from gs_render import (
    remove_gaussians_with_mask,
    remove_gaussians_with_low_opacity,
    remove_gaussians_with_point_mesh_distance,
)
from gaussian_splatting.utils.loss_utils import l1_loss
from gaussian_splatting.dynamic_utils import (
    interpolate_motions,
    create_relation_matrix,
    knn_weights,
    get_topk_indices,
    quat2mat,
    mat2quat,
)
import pickle


def render_set(
    output_path,
    name,
    views,
    gaussians_list,
    pipeline,
    background,
    train_test_exp,
    separate_sh,
    disable_sh=False,
):

    render_path = os.path.join(output_path, name)
    makedirs(render_path, exist_ok=True)

    # view_indices = [0, 25, 50, 75, 100, 125]
    view_indices = [0, 50, 100]
    selected_views = [views[i] for i in view_indices]

    for idx, view in enumerate(tqdm(selected_views, desc="Rendering progress")):

        # view_idx = view_indices[idx]
        # view_render_path = os.path.join(render_path, '{0:05d}'.format(view_idx))
        view_render_path = os.path.join(render_path, f"{idx}")
        makedirs(view_render_path, exist_ok=True)

        for frame_idx, gaussians in enumerate(gaussians_list):

            if disable_sh:
                override_color = gaussians.get_features_dc.squeeze()
                results = render(
                    view,
                    gaussians,
                    pipeline,
                    background,
                    override_color=override_color,
                    use_trained_exp=train_test_exp,
                    separate_sh=separate_sh,
                )
            else:
                results = render(
                    view,
                    gaussians,
                    pipeline,
                    background,
                    use_trained_exp=train_test_exp,
                    separate_sh=separate_sh,
                )

            rendering = results["render"]

            torchvision.utils.save_image(
                rendering,
                os.path.join(view_render_path, "{0:05d}".format(frame_idx) + ".png"),
            )


def axis_angle_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    angle = torch.linalg.norm(axis_angle)
    if angle < 1e-8:
        return torch.eye(3, device=axis_angle.device, dtype=axis_angle.dtype)
    axis = axis_angle / angle
    x, y, z = axis
    cos = torch.cos(angle)
    sin = torch.sin(angle)
    one_minus = 1 - cos
    row0 = torch.stack(
        [cos + x * x * one_minus, x * y * one_minus - z * sin, x * z * one_minus + y * sin]
    )
    row1 = torch.stack(
        [y * x * one_minus + z * sin, cos + y * y * one_minus, y * z * one_minus - x * sin]
    )
    row2 = torch.stack(
        [z * x * one_minus - y * sin, z * y * one_minus + x * sin, cos + z * z * one_minus]
    )
    return torch.stack([row0, row1, row2], dim=0)


def quaternion_multiply(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def apply_rigid_transform(points: torch.Tensor, rot: torch.Tensor, trans: torch.Tensor) -> torch.Tensor:
    return (points @ rot.T) + trans


def optimize_ctrl_pts_transform(
    gaussians,
    viewpoint_cam,
    pipeline,
    background,
    train_test_exp,
    separate_sh,
    disable_sh=False,
    steps: int = 50,
    lr: float = 1e-2,
):
    if steps <= 0:
        rot = torch.eye(3, device="cuda")
        trans = torch.zeros(3, device="cuda")
        return rot, trans

    rot_vec = torch.nn.Parameter(torch.zeros(3, device="cuda"))
    trans = torch.nn.Parameter(torch.zeros(3, device="cuda"))
    optimizer = torch.optim.Adam([rot_vec, trans], lr=lr)

    gt_image = viewpoint_cam.original_image.cuda()
    if viewpoint_cam.alpha_mask is not None:
        alpha_mask = viewpoint_cam.alpha_mask.cuda()
        gt_image = gt_image * alpha_mask

    base_xyz = gaussians.get_xyz.detach()
    base_rot = gaussians.get_rotation.detach()

    for step in range(steps):
        optimizer.zero_grad()
        rot_mat = axis_angle_to_matrix(rot_vec)
        xyz = apply_rigid_transform(base_xyz, rot_mat, trans)

        base_quat = mat2quat(rot_mat[None]).repeat(base_rot.shape[0], 1)
        rotated_quat = quaternion_multiply(base_quat, base_rot)
        rotated_quat = torch.nn.functional.normalize(rotated_quat, dim=-1)

        gaussians._xyz = xyz
        gaussians._rotation = rotated_quat

        if disable_sh:
            override_color = gaussians.get_features_dc.squeeze()
            render_pkg = render(
                viewpoint_cam,
                gaussians,
                pipeline,
                background,
                override_color=override_color,
                use_trained_exp=train_test_exp,
                separate_sh=separate_sh,
            )
        else:
            render_pkg = render(
                viewpoint_cam,
                gaussians,
                pipeline,
                background,
                use_trained_exp=train_test_exp,
                separate_sh=separate_sh,
            )

        image = render_pkg["render"][:3, ...]
        if viewpoint_cam.occ_mask is not None:
            occ_mask = viewpoint_cam.occ_mask.cuda()
            inv_occ_mask = 1.0 - occ_mask
            image = image * inv_occ_mask.unsqueeze(0)

        loss = l1_loss(image, gt_image)
        loss.backward()
        optimizer.step()

    final_rot = axis_angle_to_matrix(rot_vec.detach())
    final_trans = trans.detach()
    gaussians._xyz = base_xyz
    gaussians._rotation = base_rot
    return final_rot, final_trans


def render_sets(
    dataset: ModelParams,
    iteration: int,
    pipeline: PipelineParams,
    skip_train: bool,
    skip_test: bool,
    separate_sh: bool,
    remove_gaussians: bool = False,
    name: str = "dynamic",
    output_dir: str = "./gaussian_output_dynamic",
    align_steps: int = 50,
    align_lr: float = 1e-2,
):
    output_path = output_dir

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

    # remove gaussians that are outside the mask
    if remove_gaussians:
        gaussians = remove_gaussians_with_mask(gaussians, scene.getTrainCameras())

    # remove gaussians that are low opacity
    gaussians = remove_gaussians_with_low_opacity(gaussians)

    # remove gaussians that are far from the mesh
    # gaussians = remove_gaussians_with_point_mesh_distance(gaussians, scene.mesh_sampled_points, dist_threshold=0.01)

    # rollout
    exp_name = dataset.source_path.split("/")[-1]
    ctrl_pts_path = f"./experiments/{exp_name}/inference.pkl"
    with open(ctrl_pts_path, "rb") as f:
        ctrl_pts = pickle.load(f)  # (n_frames, n_ctrl_pts, 3) ndarray
    ctrl_pts = torch.tensor(ctrl_pts, dtype=torch.float32, device="cuda")

    align_view = scene.getTrainCameras()[0]
    rot_align, trans_align = optimize_ctrl_pts_transform(
        gaussians,
        align_view,
        pipeline,
        background,
        dataset.train_test_exp,
        separate_sh,
        disable_sh=dataset.disable_sh,
        steps=align_steps,
        lr=align_lr,
    )
    with torch.no_grad():
        ctrl_pts = apply_rigid_transform(ctrl_pts, rot_align, trans_align)

        xyz_0 = apply_rigid_transform(gaussians.get_xyz, rot_align, trans_align)
        rgb_0 = gaussians.get_features_dc.squeeze(1)
        quat_0 = gaussians.get_rotation
        base_quat = mat2quat(rot_align[None]).repeat(quat_0.shape[0], 1)
        quat_0 = torch.nn.functional.normalize(
            quaternion_multiply(base_quat, quat_0), dim=-1
        )
        opa_0 = gaussians.get_opacity

        # print(gaussians.get_features_dc.shape)   # (N, 1, 3)
        # print(gaussians.get_features_rest.shape) # (N, 15, 3)

        print("===== Number of steps: ", ctrl_pts.shape[0])
        print("===== Number of control points: ", ctrl_pts.shape[1])
        print("===== Number of gaussians: ", gaussians.get_xyz.shape[0])

        n_steps = ctrl_pts.shape[0]

        # rollout
        xyz, rgb, quat, opa = rollout(xyz_0, rgb_0, quat_0, opa_0, ctrl_pts, n_steps)

        # interpolate smoothly
        change_points = (
            (xyz - torch.cat([xyz[0:1], xyz[:-1]], dim=0))
            .norm(dim=-1)
            .sum(dim=-1)
            .nonzero()
            .squeeze(1)
        )
        change_points = torch.cat([torch.tensor([0]), change_points])
        for i in range(1, len(change_points)):
            start = change_points[i - 1]
            end = change_points[i]
            if end - start < 2:  # 0 or 1
                continue
            xyz[start:end] = torch.lerp(
                xyz[start][None],
                xyz[end][None],
                torch.linspace(0, 1, end - start + 1).to(xyz.device)[:, None, None],
            )[:-1]
            rgb[start:end] = torch.lerp(
                rgb[start][None],
                rgb[end][None],
                torch.linspace(0, 1, end - start + 1).to(rgb.device)[:, None, None],
            )[:-1]
            quat[start:end] = torch.lerp(
                quat[start][None],
                quat[end][None],
                torch.linspace(0, 1, end - start + 1).to(quat.device)[:, None, None],
            )[:-1]
            opa[start:end] = torch.lerp(
                opa[start][None],
                opa[end][None],
                torch.linspace(0, 1, end - start + 1).to(opa.device)[:, None, None],
            )[:-1]
        quat = torch.nn.functional.normalize(quat, dim=-1)

        gaussians_list = []
        for i in range(n_steps):
            gaussians_i = copy.deepcopy(gaussians)
            gaussians_i._xyz = xyz[i].to("cuda")
            gaussians_i._features_dc = rgb[i].unsqueeze(1).to("cuda")
            gaussians_i._rotation = quat[i].to("cuda")
            gaussians_i._opacity = gaussians_i.inverse_opacity_activation(opa[i]).to(
                "cuda"
            )
            gaussians_i._scaling = gaussians._scaling
            gaussians_list.append(gaussians_i)

        views = scene.getTestCameras()

        render_set(
            output_path,
            name,
            views,
            gaussians_list,
            pipeline,
            background,
            dataset.train_test_exp,
            separate_sh,
            disable_sh=dataset.disable_sh,
        )


def rollout(xyz_0, rgb_0, quat_0, opa_0, ctrl_pts, n_steps, device="cuda"):
    # store results
    xyz = xyz_0.cpu()[None].repeat(n_steps, 1, 1)  # (n_steps, n_gaussians, 3)
    rgb = rgb_0.cpu()[None].repeat(n_steps, 1, 1)  # (n_steps, n_gaussians, 3)
    quat = quat_0.cpu()[None].repeat(n_steps, 1, 1)  # (n_steps, n_gaussians, 4)
    opa = opa_0.cpu()[None].repeat(n_steps, 1, 1)  # (n_steps, n_gaussians, 1)

    # init relation matrix
    init_particle_pos = ctrl_pts[0]
    relations = get_topk_indices(init_particle_pos, K=16)

    all_pos = xyz_0
    all_rot = quat_0

    for i in tqdm(range(1, n_steps), desc="Rollout progress", dynamic_ncols=True):

        prev_particle_pos = ctrl_pts[i - 1]
        cur_particle_pos = ctrl_pts[i]

        # relations = get_topk_indices(prev_particle_pos, K=16)

        # interpolate all_pos and particle_pos
        chunk_size = 20_000
        num_chunks = (len(all_pos) + chunk_size - 1) // chunk_size
        for j in range(num_chunks):
            start = j * chunk_size
            end = min((j + 1) * chunk_size, len(all_pos))
            all_pos_chunk = all_pos[start:end]
            all_rot_chunk = all_rot[start:end]
            weights = knn_weights(prev_particle_pos, all_pos_chunk, K=16)
            all_pos_chunk, all_rot_chunk, _ = interpolate_motions(
                bones=prev_particle_pos,
                motions=cur_particle_pos - prev_particle_pos,
                relations=relations,
                weights=weights,
                xyz=all_pos_chunk,
                quat=all_rot_chunk,
            )
            all_pos[start:end] = all_pos_chunk
            all_rot[start:end] = all_rot_chunk

        quat[i] = all_rot.cpu()
        xyz[i] = all_pos.cpu()
        rgb[i] = rgb[i - 1].clone()
        opa[i] = opa[i - 1].clone()

    return xyz, rgb, quat, opa


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--remove_gaussians", action="store_true")
    parser.add_argument("--name", default="sceneA", type=str)
    parser.add_argument("--output_dir", default="./gaussian_output_dynamic", type=str)
    parser.add_argument("--align_steps", default=50, type=int)
    parser.add_argument("--align_lr", default=1e-2, type=float)
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    render_sets(
        model.extract(args),
        args.iteration,
        pipeline.extract(args),
        args.skip_train,
        args.skip_test,
        SPARSE_ADAM_AVAILABLE,
        args.remove_gaussians,
        args.name,
        args.output_dir,
        args.align_steps,
        args.align_lr,
    )

    with open("./rendering_finished_dynamic.txt", "a") as f:
        f.write("Rendering finished of " + args.name + "\n")
