"""Problem 1: transformer shapes, resource accounting, and public references."""
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
from typing import cast
from typing_extensions import TypedDict
from model_config import LMConfig
from model_config import LMConfigData
from json_types import JSONValue
from modeling import AutoregressiveLM


class RunRecord(TypedDict):
    """One archived training run in the public A5 manifest."""
    cell_id: str  # Stable run identifier used by checkpoint references.
    depth: int  # Number of transformer blocks.
    width: int  # Residual-stream width.
    seed: int  # Initialization and data-order seed.
    tokens: int  # Training token positions processed.
    checkpoint: str | None  # Relative retained-checkpoint path, if kept.
    sha256: str  # Checkpoint digest; empty when no checkpoint was kept.
    architecture: dict[str, JSONValue]  # Serialized LMConfig.
    history: str  # Relative compressed metrics path.
    val_loss: float | None  # Final validation loss, if recorded.
    parameters: int  # Total model parameter count.
    url: str  # Link to the archived run's public record.


class CheckpointReference(TypedDict):
    """Minimal checkpoint metadata needed to restore a model."""
    architecture: dict[str, JSONValue]  # Serialized LMConfig.
    checkpoint: str  # Relative path to the retained state dictionary.
    sha256: str  # Expected state-dictionary digest.


class Manifest(TypedDict):
    """Release metadata and archived runs."""
    published_at: str  # Publication timestamp displayed with plots.
    runs: list[RunRecord]  # Individual training trials.

DEPTHS = tuple(range(4, 11))
RATIOS = (16, 32, 64, 128, 256)
PUBLIC_PROJECT = 'hashimoto-group/public-alchemy-a5'
PUBLIC_URL = 'https://wandb.ai/' + PUBLIC_PROJECT
RELEASE_TAG = 'a5-capacity-v1'
EXTREMES = {'deep_skinny': (62, 192), 'shallow_wide': (1, 1280)}
SHARED_ROOT = Path(os.environ.get('A5_REFERENCE_ROOT', '/root/shared_data/a5_capacity/v1'))


def architecture(depth: int = 8, width: int = 512, vocab: int = 4096, context: int = 1024) -> LMConfig:
    head = math.gcd(width, 64)
    return LMConfig(f'd{depth}-w{width}', vocab, context, width, int(3.5*width),
                    depth, width//head, width//head, head_dim=head)


def parameters(config: LMConfig) -> int:
    d, w, i, v = config.num_hidden_layers, config.hidden_size, config.intermediate_size, config.vocab_size
    return 2*v*w + d*(4*w*w + 3*w*i + 2*w + 2*config.head_dim) + w


def training_flops(config: LMConfig, tokens: int = 614_400_000, *, depth: int | None = None) -> int:
    """Analytic estimate including attention products, rather than wall time."""
    d, w, i, t = config.num_hidden_layers, config.hidden_size, config.intermediate_size, config.context_length
    if depth is not None:
        d = depth  # Looped models execute more blocks than they store.
    return tokens*(6*(d*(4*w*w + 3*w*i) + config.vocab_size*w) + 12*d*t*w)


def grid() -> list[LMConfig]:
    return [architecture(d, ratio*d) for ratio in RATIOS for d in DEPTHS]


def manifest(root: str | Path = SHARED_ROOT) -> Manifest:
    path = Path(root)/'manifest.json'
    if not path.exists():
        raise FileNotFoundError(
            f'No A5 reference manifest at {path}. Mount the course shared-data volume '
            'or set A5_REFERENCE_ROOT to a local copy; see README.md for the release location.')
    return cast(Manifest, json.loads(path.read_text()))


def runs(*, depth: int | None = None, width: int | None = None, seed: int | None = None,
         retained: bool = False, root: str | Path = SHARED_ROOT) -> list[RunRecord]:
    return [r for r in manifest(root)['runs']
            if (depth is None or r['depth'] == depth) and (width is None or r['width'] == width)
            and (seed is None or r['seed'] == seed) and (not retained or r['checkpoint'] is not None)]


def best(depth: int = 8, width: int = 512, seed: int = 42, *, root: str | Path = SHARED_ROOT) -> RunRecord:
    candidates = [r for r in runs(depth=depth, width=width, seed=seed, retained=True, root=root)
                  if r['val_loss'] is not None and math.isfinite(r['val_loss'])]
    if not candidates:
        raise ValueError('No finite retained checkpoint for this architecture/seed.')
    return min(candidates, key=lambda r: cast(float, r['val_loss']))


def load_history(run: RunRecord | None = None, root: str | Path = SHARED_ROOT) -> JSONValue:
    """Unsampled archived metrics, without a W&B API request."""
    run = best(root=root) if run is None else run
    with gzip.open(Path(root)/run['history'], 'rt') as f:
        return cast(JSONValue, json.load(f))


def load_model(run: RunRecord | CheckpointReference | str | None = None, root: str | Path = SHARED_ROOT,
               device: str = 'cuda', verify: bool = True) -> AutoregressiveLM:
    """Load a retained raw state dictionary using its manifest architecture."""
    import torch
    from modeling import LlamaRotaryEmbedding
    run_data: RunRecord | CheckpointReference
    if run is None:
        run_data = best(root=root)
    elif isinstance(run, str):
        run_data = next(r for r in manifest(root)['runs'] if r['cell_id'] == run)
    else:
        run_data = run
    if run_data['checkpoint'] is None:
        raise ValueError('This LR trial has curves but its weights were not retained.')
    path = Path(root)/run_data['checkpoint']
    if verify:
        digest = hashlib.sha256()
        with path.open('rb') as f:
            while block := f.read(8*1024**2):
                digest.update(block)
        if digest.hexdigest() != run_data['sha256']:
            raise ValueError(f'Checkpoint checksum failed: {path}')
    config = LMConfig.from_dict(cast(LMConfigData, run_data['architecture']))
    with torch.device('meta'):
        model = AutoregressiveLM(config, qk_norm=True)
    state = torch.load(path, map_location=device, weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True, assign=True)
    # RoPE frequencies are nonpersistent, so the checkpoint cannot fill them.
    model.model.rotary_emb = LlamaRotaryEmbedding(config).to(device)
    return model.eval()


def plot_loss_vs_parameters(release: Manifest,
                            output: str | Path = 'plots/a5_capacity/loss_vs_parameters.png') -> Path:
    """Problem 1(a): all LR trials faintly; best available LR at each shape."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows = [r for r in release['runs'] if r['seed'] == 42 and r['tokens'] == 614_400_000
            and r['depth'] in DEPTHS and r['width'] in [ratio*r['depth'] for ratio in RATIOS]
            and r['val_loss'] is not None and math.isfinite(r['val_loss'])]
    if not rows:
        raise ValueError('No finite seed-42, full-budget ratio-grid runs in this manifest.')
    # Use every completed history, including trials with no retained checkpoint.
    selected: dict[tuple[int, int], RunRecord] = {}
    for row in rows:
        shape = row['depth'], row['width']
        if shape not in selected or cast(float, row['val_loss']) < cast(float, selected[shape]['val_loss']):
            selected[shape] = row

    style = {'font.family':'serif', 'font.serif':['Palatino', 'P052', 'DejaVu Serif'],
             'font.size':11, 'axes.spines.top':False, 'axes.spines.right':False}
    colors = ('#5178D5', '#7030A0', '#2B8D6E', '#F8961E', '#C7A020')
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(7, 5))
        for ratio, color in zip(RATIOS, colors):
            trials = [r for r in rows if r['width'] == ratio*r['depth']]
            points = [selected[d, ratio*d] for d in DEPTHS if (d, ratio*d) in selected]
            ax.scatter([r['parameters']/1e6 for r in trials], [cast(float, r['val_loss']) for r in trials],
                       color=color, s=16, alpha=.15)
            ax.plot([r['parameters']/1e6 for r in points], [cast(float, r['val_loss']) for r in points],
                    'o-', color=color, linewidth=1.5, markersize=5, label=f'W/D = {ratio}')
        ax.set(xscale='log', xlabel='Total parameters (millions)',
               ylabel='Validation loss (nats / next token)',
               title='Depth and width at 614.4M training positions')
        ticks = (1, 3, 10, 30, 100, 300, 1000)
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.set_xlim(min(r['parameters'] for r in rows)/1.2e6,
                    max(r['parameters'] for r in rows)*1.2e-6)
        ax.grid(True, which='major', linestyle=':', alpha=.3)
        ax.legend(title='Best available LR at each shape', frameon=False, fontsize=9)
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=300, bbox_inches='tight')
        plt.close(fig)
    print(f'{output}: {len(selected)}/35 shapes, {len(rows)} LR trials; snapshot {release["published_at"]}')
    return output


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Plot the supplied losses against total parameters.')
    parser.add_argument('--local', action='store_true', help='Read a mounted/local A5_REFERENCE_ROOT.')
    args = parser.parse_args()
    if args.local:
        release = manifest()
    else:
        # Fetch just the manifest on a Modal CPU; draw and save the PNG locally.
        import modal
        from modal_utils import app, build_image, VOLUME_MOUNTS, MODAL_ENVIRONMENT
        remote = app.function(image=build_image(), volumes=VOLUME_MOUNTS,
                              cpu=1, memory=1024, timeout=300)(manifest)
        with modal.enable_output(), app.run(environment_name=MODAL_ENVIRONMENT):
            release = remote.remote()
    plot_loss_vs_parameters(release)
