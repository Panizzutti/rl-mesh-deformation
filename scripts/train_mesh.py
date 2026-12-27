"""Train an XYZ graph matcher with REINFORCE on synthetic mesh pairs."""
import csv
from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig

from rlmd.data.meshes import synthetic_pairs
from rlmd.evaluation.matchers import LearnedMatcher, StochasticLearnedMatcher
from rlmd.evaluation.scenarios.mesh import evaluate_mesh
from rlmd.evaluation.scenarios.mesh_fixed import mesh_graph, nearest_vertex
from rlmd.training import METRIC_COLUMNS, BanditObjective, RematchObjective, ScalarBaseline
from rlmd.training.mesh import MeshFeatures, MeshReward


def train(cfg, output_dir):
    if min(cfg.steps, cfg.eval.every, cfg.temperature) <= 0:
        raise ValueError("steps, eval.every and temperature must be positive")
    torch.manual_seed(cfg.seed)
    device = cfg.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model = MeshFeatures(cfg.width).to(device)
    policy = StochasticLearnedMatcher(model, temperature=cfg.temperature)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scenario = instantiate(cfg.fixed)
    objective_type = BanditObjective if scenario.rematch_every is None else RematchObjective
    baseline = ScalarBaseline("ema", momentum=0.9)
    options = dict(subdivisions=cfg.subdivisions, device=device)
    val_src, val_tgt = synthetic_pairs(
        cfg.eval.batch_size, **options,
        generator=torch.Generator(device=device).manual_seed(cfg.eval.seed),
    )
    graphs = mesh_graph(val_src), mesh_graph(val_tgt)

    with (output / "training.csv").open("w", newline="") as log, \
            (output / "evaluation.csv").open("w", newline="") as evaluation:
        writer = csv.DictWriter(log, fieldnames=["step", *METRIC_COLUMNS])
        writer.writeheader()
        report = csv.writer(evaluation)
        report.writerow(["step", "method", "sample_idx", "metric", "value"])

        def score(step, method, V):
            values = evaluate_mesh((V, val_src[1]), val_tgt, num_samples=cfg.eval.num_samples,
                                   seed=cfg.eval.seed + 1)
            for metric, scores in values.items():
                for index, value in enumerate(scores.tolist()):
                    report.writerow([step, method, index, metric, value])
            print(f"{step:4} {method:8} Chamfer {values['chamfer_sym'].mean().item():.6f}",
                  flush=True)
            evaluation.flush()

        score(0, "initial", val_src[0])
        score(0, "knn", scenario.run(*graphs, nearest_vertex))
        for step in range(cfg.steps + 1):
            if step:
                src, tgt = synthetic_pairs(cfg.batch_size, **options)
                reward = MeshReward(src[1], tgt[1], cfg.reward_samples, cfg.w_normal)
                objective = objective_type(scenario, reward, baseline, cfg.entropy_coef)
                model.train()
                opt.zero_grad(set_to_none=True)
                update = objective.compute(policy, mesh_graph(src), mesh_graph(tgt))
                update.loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                writer.writerow(dict(step=step, **update.metrics))
            if step % cfg.eval.every == 0 or step == cfg.steps:
                greedy = LearnedMatcher(model, temperature=cfg.temperature)
                score(step, "learned", scenario.run(*graphs, greedy))
                # Use common random numbers at each evaluation without affecting
                # subsequent training pairs or policy draws.
                with torch.random.fork_rng(), torch.no_grad():
                    torch.manual_seed(cfg.eval.seed + 2)
                    score(step, "sampled", scenario.run(*graphs, policy))
                log.flush()
                if step:
                    torch.save({
                        "feature_extractor_state_dict": model.state_dict(),
                        "rematch_every": scenario.rematch_every,
                        "temperature": cfg.temperature, "width": cfg.width, "step": step,
                    }, output / "matcher.tmp")
                    (output / "matcher.tmp").replace(output / "matcher.pt")
    print(f"Wrote {output}")


@hydra.main(version_base=None, config_path="../configs", config_name="train_mesh")
def main(cfg: DictConfig) -> None:
    train(cfg, HydraConfig.get().runtime.output_dir)


if __name__ == "__main__":
    main()
