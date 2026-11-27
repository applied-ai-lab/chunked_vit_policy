"""
Usage:
python eval.py --checkpoint data/outputs/<date>/<run>/checkpoints/latest.ckpt -o data/eval_output

--vit-attention-viz (ViT vision encoder only) also writes the patch attention of the episodes the
runner records videos for to <output_dir>/vit_attention/: annotated frames, attention.npz,
summary.json and report.html (see chunked_policy/common/vit_attention_viz.py).
"""

import sys
# use line-buffering for both stdout and stderr
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode='w', buffering=1)

import os
import pathlib
import click
import hydra
import torch
import dill
import wandb
import json
from chunked_policy.workspace.base_workspace import BaseWorkspace
from chunked_policy.model.vision.vit_obs_encoder import VitObsEncoder
from chunked_policy.common.vit_attention_viz import VitAttentionRecorder, default_record_idxs

@click.command()
@click.option('-c', '--checkpoint', required=True)
@click.option('-o', '--output_dir', required=True)
@click.option('-d', '--device', default='cuda:0')
@click.option('--vit-attention-viz', is_flag=True,
    help='Record and visualize the ViT patch attention (needs policy.vision_encoder=vit).')
def main(checkpoint, output_dir, device, vit_attention_viz):
    if os.path.exists(output_dir):
        click.confirm(f"Output path {output_dir} already exists! Overwrite?", abort=True)
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # load checkpoint
    payload = torch.load(open(checkpoint, 'rb'), pickle_module=dill)
    cfg = payload['cfg']
    cls = hydra.utils.get_class(cfg._target_)
    workspace = cls(cfg, output_dir=output_dir)
    workspace: BaseWorkspace
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    
    # get policy from workspace
    policy = workspace.model
    if cfg.training.use_ema:
        policy = workspace.ema_model
    
    device = torch.device(device)
    policy.to(device)
    policy.eval()
    if vit_attention_viz and not isinstance(getattr(policy, 'obs_encoder', None), VitObsEncoder):
        raise click.UsageError("--vit-attention-viz needs a checkpoint trained with policy.vision_encoder=vit, "
            f"this one uses {cfg.policy.get('vision_encoder', 'no vision encoder')}")
    
    # run eval
    env_runner = hydra.utils.instantiate(
        cfg.task.env_runner,
        output_dir=output_dir)
    if vit_attention_viz:
        recorder = VitAttentionRecorder(policy, env_runner, default_record_idxs(
            env_runner, cfg.task.env_runner.n_train_vis, cfg.task.env_runner.n_test_vis))
        with recorder:
            runner_log = env_runner.run(policy)
        recorder.write(os.path.join(output_dir, 'vit_attention'), runner_log, meta={
            'task': cfg.task.name,
            'policy': cfg.policy._target_.split('.')[-1],
            'checkpoint': checkpoint,
        })
    else:
        runner_log = env_runner.run(policy)
    
    # dump log to json
    json_log = dict()
    for key, value in runner_log.items():
        if isinstance(value, wandb.sdk.data_types.video.Video):
            json_log[key] = value._path
        else:
            json_log[key] = value
    out_path = os.path.join(output_dir, 'eval_log.json')
    json.dump(json_log, open(out_path, 'w'), indent=2, sort_keys=True)

if __name__ == '__main__':
    main()
