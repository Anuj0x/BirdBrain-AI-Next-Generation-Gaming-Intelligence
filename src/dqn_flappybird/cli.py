"""Command line interface for DQN-FlappyBird."""

import click
from pathlib import Path


@click.group()
@click.version_option(package_name="dqn-flappybird")
def cli():
    """DQN-FlappyBird: Modern Double Q-Learning Agent for Flappy Bird."""
    pass


@cli.command()
@click.option('--config', default='configs/default.yaml',
              help='Configuration file path')
@click.option('--seed', type=int, default=None,
              help='Random seed for reproducibility')
def train(config: str, seed: int):
    """Train the DQN agent on Flappy Bird."""
    from .train import main

    # Override seed in config if provided
    if seed is not None:
        import os
        os.environ['DQN_SEED'] = str(seed)

    # Set config path (Hydra will handle loading)
    import os
    os.environ['DQN_CONFIG'] = config

    main()


@cli.command()
@click.argument('checkpoint', type=click.Path(exists=True))
@click.option('--episodes', type=int, default=10,
              help='Number of evaluation episodes')
@click.option('--render/--no-render', default=False,
              help='Render gameplay during evaluation')
@click.option('--record', type=click.Path(), default=None,
              help='Path to save gameplay recording')
def evaluate(checkpoint: str, episodes: int, render: bool, record: str):
    """Evaluate a trained agent."""
    from .evaluate import evaluate_agent

    checkpoint_path = Path(checkpoint)
    record_path = Path(record) if record else None

    evaluate_agent(
        checkpoint_path=checkpoint_path,
        num_episodes=episodes,
        render=render,
        record_path=record_path
    )


@cli.command()
@click.option('--config', default='configs/default.yaml',
              help='Configuration file path')
def demo(config: str):
    """Run a demonstration of the trained agent."""
    from .demo import run_demo

    config_path = Path(config)
    run_demo(config_path)


@cli.command()
@click.option('--output', default='docs/images',
              type=click.Path(),
              help='Output directory for figures')
def plot(output: str):
    """Generate training plots and visualizations."""
    from .plot import generate_plots

    output_dir = Path(output)
    output_dir.mkdir(exist_ok=True, parents=True)

    generate_plots(output_dir)


@cli.command()
@click.argument('src', type=click.Path(exists=True))
@click.argument('dst', type=click.Path())
@click.option('--format', type=click.Choice(['mp4', 'gif', 'avi']),
              default='mp4', help='Output video format')
@click.option('--fps', type=int, default=30,
              help='Frames per second for output video')
def convert(src: str, dst: str, format: str, fps: int):
    """Convert gameplay recordings to different formats."""
    from .convert import convert_video

    src_path = Path(src)
    dst_path = Path(dst)

    convert_video(src_path, dst_path, format, fps)


if __name__ == '__main__':
    cli()
