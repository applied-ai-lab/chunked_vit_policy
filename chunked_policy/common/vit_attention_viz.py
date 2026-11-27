"""
Patch attention of the ViT vision encoder (VitObsEncoder / MinVit) during evaluation.

VitAttentionRecorder registers forward hooks on the policy's ViTs (the model code is unchanged)
and, at every policy step, records for the latest observation step of each env:
- the cropped camera image the ViT sees,
- per layer and head, the attention each patch receives (averaged over the query patches),
- the attention rollout (Abnar & Zuidema, 2020) over all layers: R[i, j] is how much output
  token i draws from input patch j, with the residual connection mixed in as 0.5*A + 0.5*I.
  MinVit has no CLS token and the encoder flattens all output tokens, so the saliency of a
  patch is its rollout averaged over the output tokens, R.mean(0).

write() then saves to <output_dir>/vit_attention/:
- frames/<prefix>_<seed>/<camera>/step_XXXX.png  annotated observations of the recorded episodes
- attention.npz                                  the recorded arrays
- summary.json                                   per-episode success and mean saliency maps
- report.html                                    self-contained interactive evaluation report

Usage: python eval.py -c <vit checkpoint> -o <dir> --vit-attention-viz
"""
import base64
import collections
import io
import json
import math
import pathlib

import einops
import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image, ImageDraw, ImageFont

from chunked_policy.model.vision.vit_obs_encoder import VitObsEncoder

REPORT_TEMPLATE = pathlib.Path(__file__).with_name('vit_attention_report.html')
# the report embeds all data, keep it openable (and publishable) as a single file
REPORT_MAX_BYTES = 14 * 1024 * 1024
# above this many patches the full rollout matrix (click a patch to see where it looks) is left out
REPORT_MAX_ROLLOUT_PATCHES = 256


def patch_geometry(vit):
    """Effective stride and receptive field (pixels) of MinVit's patch embedding convs."""
    stride, field = 1, 1
    for m in vit.patch_embed.modules():
        if isinstance(m, torch.nn.Conv2d):
            field += (m.kernel_size[0] - 1) * stride
            stride *= m.stride[0]
    side = int(round(math.sqrt(vit.num_patches)))
    assert side * side == vit.num_patches
    return {'grid': side, 'stride': stride, 'field': field}


def attention_probs(mha, x, attn_mask=None):
    """Recompute the softmax attention of MinVit's MultiHeadAttention (it uses fused SDPA)."""
    qkv = mha.qkv_proj(x)
    q, k, _ = einops.rearrange(qkv, "b t (k h d) -> b k h t d", k=3, h=mha.num_head).unbind(1)
    logits = (q @ k.transpose(-2, -1)) * q.shape[-1] ** -0.5
    if attn_mask is not None:
        logits = logits.masked_fill(~attn_mask, float('-inf')) if attn_mask.dtype == torch.bool \
            else logits + attn_mask
    return logits.float().softmax(dim=-1)


def attention_rollout(attns):
    """attns: list over layers of (B,H,N,N) -> (B,N,N) rollout with the residual connection."""
    eye = torch.eye(attns[0].shape[-1], device=attns[0].device)
    rollout = eye.expand(attns[0].shape[0], -1, -1)
    for attn in attns:
        a = 0.5 * attn.mean(dim=1) + 0.5 * eye
        a = a / a.sum(dim=-1, keepdim=True)
        rollout = a @ rollout
    return rollout


class VitAttentionRecorder:
    def __init__(self, policy, env_runner, record_idxs):
        """
        policy: a vision policy whose obs_encoder is a VitObsEncoder
        env_runner: the RobomimicVisionRunner that will run the policy
        record_idxs: indices into the runner's inits (train first, then test) to record frames for;
            the mean saliency is accumulated for all of them
        """
        encoder = getattr(policy, 'obs_encoder', None)
        if not isinstance(encoder, VitObsEncoder):
            raise ValueError(
                "--vit-attention-viz needs a policy trained with policy.vision_encoder=vit, "
                f"this checkpoint's vision encoder is {type(encoder).__name__}")
        self.policy = policy
        self.encoder = encoder
        self.n_obs_steps = policy.n_obs_steps
        self.n_envs = len(env_runner.env_fns)
        self.n_inits = len(env_runner.env_init_fn_dills)
        self.env_seeds = env_runner.env_seeds
        self.env_prefixs = env_runner.env_prefixs
        self.n_action_steps = env_runner.n_action_steps
        self.record_idxs = set(record_idxs)
        self.cameras = list(encoder.rgb_keys)
        self.geometry = {key: patch_geometry(encoder.vit[key]) for key in self.cameras}
        self.depth = len(encoder.vit[self.cameras[0]].net)
        self.num_head = encoder.vit[self.cameras[0]].net[0].mha.num_head

        # frames[(init_idx, camera)] -> list of per-step dicts
        self.frames = collections.defaultdict(list)
        # saliency sum and count per (init_idx, camera), for all episodes
        self.saliency_sum = dict()
        self.saliency_count = collections.Counter()

        self.chunk_idx = -1
        self.step = -1
        self._layer_attns = list()
        self._input = None
        self._handles = list()
        self._policy_reset = None

    # ========= hooks ==========
    def attach(self):
        self._handles.append(self.encoder.register_forward_pre_hook(self._on_encoder))
        for key in self.cameras:
            vit = self.encoder.vit[key]
            self._handles.append(vit.register_forward_pre_hook(self._on_vit_input))
            for layer in vit.net:
                self._handles.append(layer.mha.register_forward_hook(self._on_mha))
            self._handles.append(vit.register_forward_hook(
                lambda module, args, output, key=key: self._on_vit_output(key)))
        # the runner calls policy.reset() before each chunk of n_envs episodes
        self._policy_reset = self.policy.reset
        def reset():
            self.chunk_idx += 1
            self.step = -1
            return self._policy_reset()
        self.policy.reset = reset
        return self

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        if self._policy_reset is not None:
            del self.policy.reset
            self._policy_reset = None

    def __enter__(self):
        return self.attach()

    def __exit__(self, *exc):
        self.detach()

    def _on_encoder(self, module, args):
        # one encoder call per predict_action
        self.step += 1

    def _on_vit_input(self, module, args):
        self._input = args[0]
        self._layer_attns = list()

    def _on_mha(self, module, args, output):
        if module.training:
            return
        x = args[0]
        attn_mask = args[1] if len(args) > 1 else None
        # only the latest obs step of each env: x is (B*To, N, D) ordered env-major
        x = x[self.n_obs_steps - 1::self.n_obs_steps]
        with torch.no_grad():
            self._layer_attns.append(attention_probs(module, x, attn_mask))

    def _on_vit_output(self, key):
        if not self._layer_attns or self.chunk_idx < 0:
            return
        with torch.no_grad():
            attns = self._layer_attns
            rollout = attention_rollout(attns)
            saliency = rollout.mean(dim=1)
            # attention received per layer and head, plus the head mean last: (B,L,H+1,N)
            received = torch.stack([a.mean(dim=2) for a in attns], dim=1)
            received = torch.cat([received, received.mean(dim=2, keepdim=True)], dim=2)
            image = self._input[self.n_obs_steps - 1::self.n_obs_steps]

        saliency = saliency.cpu().numpy()
        start = self.chunk_idx * self.n_envs
        for b in range(saliency.shape[0]):
            idx = start + b
            if idx >= self.n_inits:
                # padding envs of the last chunk
                break
            if (idx, key) in self.saliency_sum:
                self.saliency_sum[(idx, key)] += saliency[b]
            else:
                self.saliency_sum[(idx, key)] = saliency[b].astype(np.float64)
            self.saliency_count[(idx, key)] += 1
            if idx in self.record_idxs:
                # ViT input is in [-0.5, 0.5]
                img = ((image[b].float() + 0.5).clamp(0, 1) * 255).round().byte()
                self.frames[(idx, key)].append({
                    'step': self.step,
                    'image': img.permute(1, 2, 0).cpu().numpy(),
                    'saliency': saliency[b],
                    'received': received[b].cpu().numpy(),
                    'rollout': rollout[b].cpu().numpy().astype(np.float16),
                })
        self._layer_attns = list()
        self._input = None

    # ========= output ==========
    def write(self, output_dir, runner_log, meta=None):
        out = pathlib.Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        episodes = self._episodes(runner_log, out)

        arrays = dict()
        for ep in episodes:
            for key in self.cameras:
                frames = self.frames.get((ep['idx'], key))
                if not frames:
                    continue
                name = f"{ep['name']}__{key}"
                arrays[name + '__steps'] = np.array([f['step'] for f in frames])
                arrays[name + '__image'] = np.stack([f['image'] for f in frames])
                arrays[name + '__saliency'] = np.stack([f['saliency'] for f in frames])
                arrays[name + '__received'] = np.stack([f['received'] for f in frames])
                arrays[name + '__rollout'] = np.stack([f['rollout'] for f in frames])
                self._write_frames(out / 'frames' / ep['name'] / key, ep, key, frames)
        np.savez_compressed(out / 'attention.npz', **arrays)

        summary = self._summary(episodes, runner_log, meta)
        json.dump(summary, open(out / 'summary.json', 'w'), indent=2)
        self._write_report(out / 'report.html', episodes, summary)
        return summary

    def _episodes(self, runner_log, out):
        episodes = list()
        for idx in range(self.n_inits):
            prefix = self.env_prefixs[idx]
            seed = self.env_seeds[idx]
            max_reward = runner_log.get(prefix + f'sim_max_reward_{seed}')
            video = runner_log.get(prefix + f'sim_video_{seed}')
            video_path = getattr(video, '_path', None)
            if video_path is not None:
                try:
                    video_path = str(pathlib.Path(video_path).resolve().relative_to(out.resolve().parent))
                    video_path = '../' + video_path
                except ValueError:
                    pass
            episodes.append({
                'idx': idx,
                'prefix': prefix.rstrip('/'),
                'seed': int(seed),
                'name': f"{prefix.rstrip('/')}_{seed}",
                'max_reward': None if max_reward is None else float(max_reward),
                'success': None if max_reward is None else bool(max_reward >= 1.0),
                'recorded': idx in self.record_idxs,
                'video': video_path,
            })
        return episodes

    def _mean_saliency(self, idx, key):
        count = self.saliency_count[(idx, key)]
        if count == 0:
            return None
        return self.saliency_sum[(idx, key)] / count

    def _summary(self, episodes, runner_log, meta):
        n = {key: self.geometry[key]['grid'] ** 2 for key in self.cameras}
        aggregate = dict()
        for prefix in ('train', 'test'):
            for outcome in ('success', 'failure'):
                for key in self.cameras:
                    maps = [self._mean_saliency(ep['idx'], key) for ep in episodes
                        if ep['prefix'] == prefix and ep['success'] == (outcome == 'success')]
                    maps = [m for m in maps if m is not None]
                    if maps:
                        aggregate.setdefault(prefix, {}).setdefault(outcome, {})[key] = {
                            'n_episodes': len(maps),
                            'saliency': np.mean(maps, axis=0).tolist(),
                        }
        summary_episodes = list()
        for ep in episodes:
            s = {k: v for k, v in ep.items() if k != 'idx'}
            s['mean_saliency'], s['peak_over_uniform'] = dict(), dict()
            for key in self.cameras:
                m = self._mean_saliency(ep['idx'], key)
                s['mean_saliency'][key] = None if m is None else m.tolist()
                s['peak_over_uniform'][key] = None if m is None else float(m.max() * n[key])
            summary_episodes.append(s)
        return {
            'meta': meta or dict(),
            'cameras': self.cameras,
            'geometry': self.geometry,
            'depth': self.depth,
            'num_head': self.num_head,
            'n_action_steps': self.n_action_steps,
            'scores': {k: float(v) for k, v in runner_log.items() if k.endswith('mean_score')},
            'episodes': summary_episodes,
            'aggregate': aggregate,
        }

    # ----- annotated frames -----
    def _write_frames(self, folder, ep, key, frames):
        folder.mkdir(parents=True, exist_ok=True)
        for f in frames:
            outcome = {True: 'success', False: 'failure', None: ''}[ep['success']]
            header = (f"{ep['prefix']} seed {ep['seed']}  {outcome}   {key}   "
                f"policy step {f['step']} (env step {f['step'] * self.n_action_steps})")
            img = render_annotated_frame(f['image'], f['saliency'], f['received'][:, -1],
                self.geometry[key], header)
            img.save(folder / f"step_{f['step']:04d}.png")

    # ----- html report -----
    def _write_report(self, path, episodes, summary):
        recorded = [ep for ep in episodes if ep['recorded']]
        n_frames = sum(len(self.frames.get((ep['idx'], key), ())) for ep in recorded for key in self.cameras)
        # estimate the embedded size, keep every k-th step if it is too large
        stride = 1
        if n_frames > 0:
            sample = next(f for ep in recorded for key in self.cameras
                for f in self.frames.get((ep['idx'], key), ())[:1])
            key0 = next(key for ep in recorded for key in self.cameras if self.frames.get((ep['idx'], key)))
            size = len(json.dumps(self._frame_payload(sample, key0))) * n_frames
            stride = max(1, math.ceil(size / REPORT_MAX_BYTES))

        report_episodes = list()
        for ep in recorded:
            cams = dict()
            for key in self.cameras:
                frames = self.frames.get((ep['idx'], key), [])[::stride]
                cams[key] = [self._frame_payload(f, key) for f in frames]
            s = next(e for e in summary['episodes'] if e['name'] == ep['name'])
            report_episodes.append(dict(
                {k: v for k, v in ep.items() if k != 'idx'},
                peak_over_uniform=s['peak_over_uniform'],
                cams=cams))
        # background for the aggregate maps: first frame of the first recorded episode
        backgrounds = dict()
        for key in self.cameras:
            for ep in recorded:
                frames = self.frames.get((ep['idx'], key))
                if frames:
                    backgrounds[key] = encode_jpeg(frames[0]['image'])
                    break

        data = {
            'meta': summary['meta'],
            'cameras': self.cameras,
            'geometry': self.geometry,
            'depth': self.depth,
            'num_head': self.num_head,
            'n_action_steps': self.n_action_steps,
            'step_stride': stride,
            'scores': summary['scores'],
            'aggregate': summary['aggregate'],
            'backgrounds': backgrounds,
            'all_episodes': [{k: e[k] for k in ('name', 'prefix', 'seed', 'success', 'max_reward', 'peak_over_uniform')}
                for e in summary['episodes']],
            'episodes': report_episodes,
        }
        payload = json.dumps(data, separators=(',', ':')).replace('</', '<\\/')
        html = REPORT_TEMPLATE.read_text().replace('/*__VIT_ATTENTION_DATA__*/null', payload)
        path.write_text(html)

    def _frame_payload(self, f, key):
        n = self.geometry[key]['grid'] ** 2
        payload = {
            'step': f['step'],
            'img': encode_jpeg(f['image']),
            'sal': encode_u8(f['saliency']),
            'peak': round(float(f['saliency'].max() * n), 3),
            # (L, H+1, N), each map scaled to its own max
            'recv': encode_u8(f['received'], axis=-1),
        }
        if n <= REPORT_MAX_ROLLOUT_PATCHES:
            # (N, N), each row scaled to its own max
            payload['roll'] = encode_u8(f['rollout'].astype(np.float32), axis=-1)
        return payload


def default_record_idxs(env_runner, n_train_vis, n_test_vis):
    """The inits the runner also records videos for: the first n_train_vis train, n_test_vis test."""
    idxs = list()
    counts = collections.Counter()
    for idx, prefix in enumerate(env_runner.env_prefixs):
        limit = n_train_vis if prefix == 'train/' else n_test_vis
        if counts[prefix] < limit:
            idxs.append(idx)
        counts[prefix] += 1
    return idxs


# ========= encoding / drawing helpers ==========
def encode_u8(x, axis=None):
    x = np.asarray(x, dtype=np.float32)
    peak = x.max(axis=axis, keepdims=axis is not None)
    q = np.round(x / np.maximum(peak, 1e-12) * 255).astype(np.uint8)
    return base64.b64encode(q.tobytes()).decode()


def encode_jpeg(img, quality=92):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format='JPEG', quality=quality)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def heatmap_panel(image, values, geometry, scale, alpha=0.6, top_k=0):
    """Upscaled image with one colored cell per patch (min-max normalized), patch grid and top-k boxes."""
    h, w = image.shape[:2]
    base = Image.fromarray(image).resize((w * scale, h * scale), Image.BICUBIC).convert('RGBA')
    g, stride, field = geometry['grid'], geometry['stride'], geometry['field']
    v = np.asarray(values, dtype=np.float32).reshape(g, g)
    v = (v - v.min()) / max(float(v.max() - v.min()), 1e-12)
    colors = (colormaps['inferno'](v)[..., :3] * 255).astype(np.uint8)

    overlay = Image.new('RGBA', base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    # a patch's cell: its stride-sized square, centered in its receptive field
    offset = (field - stride) / 2
    def cell(r, c):
        x0 = (c * stride + offset) * scale
        y0 = (r * stride + offset) * scale
        return x0, y0, x0 + stride * scale - 1, y0 + stride * scale - 1
    for r in range(g):
        for c in range(g):
            draw.rectangle(cell(r, c), fill=tuple(colors[r, c]) + (int(alpha * 255),),
                outline=(255, 255, 255, 40))
    out = Image.alpha_composite(base, overlay)
    if top_k:
        draw = ImageDraw.Draw(out)
        font = _font(max(10, scale * 4))
        for rank, i in enumerate(np.argsort(-v.ravel())[:top_k]):
            box = cell(*divmod(int(i), g))
            draw.rectangle(box, outline=(255, 255, 255, 255), width=2)
            draw.text((box[0] + 3, box[1] + 1), str(rank + 1), fill=(255, 255, 255, 255), font=font)
    return out.convert('RGB')


def render_annotated_frame(image, saliency, layer_received, geometry, header, top_k=3):
    """
    One row of panels: observation | rollout saliency (top-k patches boxed) | per-layer head-mean
    received attention, with a header line and panel captions.
    """
    h = image.shape[0]
    scale = max(1, math.ceil(224 / h))
    n = geometry['grid'] ** 2
    panels = [(Image.fromarray(image).resize((image.shape[1] * scale, h * scale), Image.BICUBIC), 'observation')]
    panels.append((heatmap_panel(image, saliency, geometry, scale, top_k=top_k),
        f'rollout saliency (peak {saliency.max() * n:.2f}x uniform)'))
    for layer, received in enumerate(layer_received):
        panels.append((heatmap_panel(image, received, geometry, scale), f'layer {layer + 1}, head mean'))

    pad, header_h, caption_h = 8, 24, 20
    pw, ph = panels[0][0].size
    canvas = Image.new('RGB', (pad + len(panels) * (pw + pad), header_h + ph + caption_h + pad), (24, 26, 31))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 6), header, fill=(235, 236, 240), font=_font(14))
    font = _font(12)
    for i, (panel, caption) in enumerate(panels):
        x = pad + i * (pw + pad)
        canvas.paste(panel, (x, header_h))
        draw.text((x, header_h + ph + 4), caption, fill=(170, 174, 186), font=font)
    return canvas
