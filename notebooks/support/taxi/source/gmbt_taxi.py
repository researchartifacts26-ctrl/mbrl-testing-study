"""GMBT's released ACAS diffusion artifact, adapted to discrete Taxi inputs.

Li et al., ASE 2023, DOI 10.1109/ASE56229.2023.00153. Reproduction target:
lizhuo-1994/mdp_testing, commit db3f74fde1f40fe65d9e52f94f041b42ab2debff,
ACAS_Xu/diffusion.py and test_gen.py. The artifact's detached novelty loss
has ZERO gradient with respect to the denoiser. That behavior is retained and
identified, not advertised as an implementation of effective novelty guidance.
"""

from copy import deepcopy
import math

import numpy as np
import torch
from torch import nn

from search_support import (Measured, budget, native_failure, restore_torch,
                            save_checkpoint, torch_state)
from study_io import stable_seed
from taxi_task import decode, encode


VARIANT = "released_artifact_diffusion_Taxi_detached_guidance"
SOURCE_COMMIT = "db3f74fde1f40fe65d9e52f94f041b42ab2debff"


def default_settings():
    return {"variant": VARIANT, "diffusion_steps": 25, "fit_updates": 25,
            "normal_interval": 50, "generated_batch": 50,
            "beta_start": 0.0004, "beta_end": 0.02, "learning_rate": 0.0003,
            "input_encoding": "conditional_destination",
            "max_invalid_attempts": 100, "checkpoint_every": 25}


def encode_configuration(state, encoding="conditional_destination"):
    row, col, passenger, destination = decode(state)
    if passenger >= 4 or passenger == destination:
        raise ValueError("GMBT's ordinary input domain is the 300 Taxi reset states")
    if encoding == "conditional_destination":
        destination = [d for d in range(4) if d != passenger].index(destination)
        destinations = 3
    elif encoding == "independent_categories_reject":
        destinations = 4
    else:
        raise ValueError("Unknown GMBT categorical input encoding")
    return np.asarray([(row + 0.5) / 5, (col + 0.5) / 5,
                       (passenger + 0.5) / 4, (destination + 0.5) / destinations], dtype=np.float32)


def decode_configuration(vector, encoding="conditional_destination"):
    values = np.asarray(vector, dtype=float)
    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError("A generated Taxi configuration must have four finite coordinates")
    values = np.clip(values, 0, 1)
    if encoding not in {"conditional_destination", "independent_categories_reject"}:
        raise ValueError("Unknown GMBT categorical input encoding")
    sizes = np.asarray([5, 5, 4, 3 if encoding == "conditional_destination" else 4])
    fields = np.minimum(sizes - 1, np.floor(values * sizes).astype(int)).tolist()
    if encoding == "conditional_destination":
        fields[3] = [d for d in range(4) if d != fields[2]][fields[3]]
    return encode(*fields), fields[2] != fields[3]


class Denoiser(nn.Module):
    def __init__(self, timesteps):
        super().__init__()
        positions = np.arange(timesteps)[:, None]
        dimensions = np.arange(4)[None, :]
        table = positions / np.power(10000, 2 * dimensions / 4)
        table[1:, 0::2] = np.sin(table[1:, 0::2])
        table[1:, 1::2] = np.cos(table[1:, 1::2])
        table[0] = 0
        self.register_buffer("time_embedding", torch.tensor(table, dtype=torch.float32))
        self.layers = nn.Sequential(nn.Linear(4, 256), nn.ReLU(), nn.Linear(256, 512),
                                    nn.ReLU(), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 4))

    def forward(self, value, timestep):
        return self.layers(value + self.time_embedding[timestep])


class ArtifactDiffusion:
    def __init__(self, settings):
        self.settings = settings
        steps = settings["diffusion_steps"]
        if steps < 2:
            raise ValueError("The artifact samples training timesteps in [1, diffusion_steps)")
        self.betas = torch.tensor(np.linspace(math.sqrt(settings["beta_start"]),
                                               math.sqrt(settings["beta_end"]), steps) ** 2,
                                   dtype=torch.float32)
        self.alphas = 1 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.model = Denoiser(steps).cpu()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=settings["learning_rate"],
                                           weight_decay=0.01, foreach=False)
        self.updates = 0

    def fit(self, configurations, novelty, rng):
        data = np.asarray(configurations, dtype=np.float32)
        if data.ndim != 2 or data.shape[1] != 4 or len(data) != len(novelty):
            raise ValueError("Diffusion fitting needs aligned encoded inputs and actual novelty values")
        if not len(data):
            raise ValueError("The GMBT refinement buffer is empty")
        self.model.train()
        times = rng.integers(1, self.settings["diffusion_steps"], size=self.settings["fit_updates"])
        losses = []
        for timestep in times:
            index = int(rng.integers(len(data)))
            original = torch.tensor(data[index])
            t = int(timestep)
            alpha_bar = self.alpha_bars[t]
            # Deliberate artifact reproduction: its forward mean is alpha_bar*x,
            # not sqrt(alpha_bar)*x. Do not silently claim standard DDPM equations.
            noisy = alpha_bar * original + torch.sqrt(1 - alpha_bar) * torch.randn(4)
            previous_bar = self.alpha_bars[t - 1]
            target = (original * torch.sqrt(previous_bar) * self.betas[t] / (1 - alpha_bar) +
                      noisy * torch.sqrt(self.alphas[t]) * (1 - previous_bar) / (1 - alpha_bar))
            self.optimizer.zero_grad(set_to_none=True)
            prediction = self.model(noisy, t)
            denoising_loss = torch.mean((prediction - target) ** 2)
            # The released code backpropagates this independent leaf separately.
            # It cannot affect model parameters; recording it exposes that defect.
            detached_guidance = torch.tensor(float(novelty[index]) ** 2, requires_grad=True)
            denoising_loss.backward()
            detached_guidance.backward()
            self.optimizer.step()
            self.updates += 1
            losses.append({"denoising_loss": float(denoising_loss.detach()),
                           "detached_guidance_loss": float(detached_guidance.detach())})
        return losses

    def generate(self):
        self.model.eval()
        with torch.no_grad():
            value = torch.randn(4)
            for t in reversed(range(self.settings["diffusion_steps"])):
                value = self.model(value, t) + torch.sqrt(self.betas[t]) * torch.randn(4)
        return np.clip(value.numpy(), 0, 1)

    def state_dict(self):
        return {"parameters": torch_state(self.model, self.optimizer), "updates": self.updates}

    def load_state_dict(self, value):
        restore_torch(self.model, value["parameters"], self.optimizer)
        self.updates = int(value["updates"])


def run_gmbt(ctx):
    settings = {**default_settings(), **ctx.settings}
    if settings["variant"] != VARIANT:
        raise ValueError("Select the explicit released-artifact GMBT variant")
    limit = budget(ctx)
    rng = np.random.default_rng(stable_seed(ctx.seed, "gmbt", "numpy"))
    checkpoint = ctx.load("gmbt/checkpoint")
    valid_states = set(ctx.valid_states)
    completed, outer_step, generated_in_batch, refinement = 0, 0, 0, 0
    generated_count, generated_failures, normal_failures, invalid_total = 0, 0, 0, 0
    phase, inputs, novelties, counts = "normal", [], [], {}
    stop_reason = "charged_budget_reached"
    ctx.save("gmbt/reproduction_contract", {
        "variant": VARIANT, "source_commit": SOURCE_COMMIT,
        "defining_novelty_guidance_has_parameter_gradient": False,
        "forward_mean": "alpha_bar_t*x0 (released artifact)",
        "guidance_loss": "rho^2, independent gradient leaf (released artifact)",
        "interpretation": "Public-artifact reproduction; cannot support claims of effective novelty-guided learning",
        "Taxi_encoding": settings["input_encoding"],
        "conditional_encoding": "row5,col5,passenger4,destination-rank-among-other-three3; interval midpoints",
        "encoding_reason": "Bijection with 300 legal starts; no projection or random replacement of invalid neural outputs",
        "representation_repair": "Store all refinement inputs in encoded units, including generated inputs",
        "novelty_counts": "campaign-wide terminal-state identity counts",
        "normal_inputs_are_native_framework_preparation": True})
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(stable_seed(ctx.seed, "gmbt", "torch"))
        diffusion = ArtifactDiffusion(settings)
        if checkpoint is not None:
            diffusion.load_state_dict(checkpoint["diffusion"])
            torch.set_rng_state(torch.tensor(checkpoint["torch_rng"], dtype=torch.uint8))
            rng.bit_generator.state = deepcopy(checkpoint["numpy_rng"])
            completed, outer_step = checkpoint["completed"], checkpoint["outer_step"]
            generated_in_batch, refinement = checkpoint["generated_in_batch"], checkpoint["refinement"]
            generated_count, generated_failures = checkpoint["generated_count"], checkpoint["generated_failures"]
            normal_failures, invalid_total = checkpoint["normal_failures"], checkpoint["invalid_total"]
            phase, inputs, novelties, counts = (checkpoint[k] for k in ("phase", "inputs", "novelties", "counts"))
            if checkpoint.get("complete"):
                return checkpoint["summary"]

        def checkpoint_now(complete=False, summary=None):
            save_checkpoint(ctx, "gmbt/checkpoint", {
                "completed": completed, "outer_step": outer_step, "phase": phase,
                "generated_in_batch": generated_in_batch, "refinement": refinement,
                "inputs": inputs, "novelties": novelties, "counts": counts,
                "generated_count": generated_count, "generated_failures": generated_failures,
                "normal_failures": normal_failures, "invalid_total": invalid_total,
                "diffusion": diffusion.state_dict(), "torch_rng": torch.get_rng_state().tolist(),
                "numpy_rng": deepcopy(rng.bit_generator.state), "complete": complete, "summary": summary})

        while completed < limit:
            if phase == "normal" and outer_step > 0 and outer_step % settings["normal_interval"] == 0:
                with Measured(ctx, f"gmbt/refinement_{refinement:04d}", "diffusion_fit"):
                    loss_trace = diffusion.fit(inputs, novelties, rng)
                ctx.save(f"gmbt/refinement_{refinement:04d}", {
                    "inputs": len(inputs), "loss_trace": loss_trace,
                    "optimizer_updates": diffusion.updates, "guidance_gradient_is_zero": True})
                refinement += 1
                inputs, novelties = [], []
                phase, generated_in_batch = "generated", 0
                checkpoint_now()

            invalid = []
            with Measured(ctx, f"gmbt/generation_{completed:05d}", "test_generation"):
                for attempt in range(settings["max_invalid_attempts"]):
                    vector = diffusion.generate() if phase == "generated" else rng.uniform(0, 1, 4)
                    state, valid = decode_configuration(vector, settings["input_encoding"])
                    if valid and state in valid_states:
                        break
                    invalid.append({"raw_vector": vector.tolist(), "decoded_state": state,
                                    "reason": "outside_declared_reset_domain"})
                else:
                    invalid_total += len(invalid)
                    ctx.save(f"gmbt/generator_exhaustion_{completed:05d}", {"invalid_attempts": invalid})
                    stop_reason = "valid_generation_attempt_limit"
                    break
            invalid_total += len(invalid)
            record = ctx.evaluate(f"gmbt/episode_{completed:05d}", state,
                role="diffusion_generated" if phase == "generated" else "normal_guidance",
                metadata={"variant": VARIANT, "phase": phase, "raw_vector": vector.tolist(),
                          "encoded_configuration": encode_configuration(state, settings["input_encoding"]).tolist(),
                          "invalid_attempts": invalid, "refinement": refinement})
            terminal = str(int(record["end_state"]))
            counts[terminal] = counts.get(terminal, 0) + 1
            novelty = math.exp(-(counts[terminal] - 1))
            inputs.append(encode_configuration(state, settings["input_encoding"]).tolist())
            novelties.append(novelty)
            ctx.feedback(f"gmbt/novelty_{completed:05d}", {"episode_id": record["episode_id"],
                "terminal_cell": terminal, "count_after_execution": counts[terminal],
                "novelty": novelty, "native_generated_case": phase == "generated"})
            if phase == "generated":
                native_failure(ctx, f"gmbt/verdict_{completed:05d}", record)
                generated_count += 1
                generated_failures += int(bool(record["outcome"].get("failure")))
                generated_in_batch += 1
                if generated_in_batch == settings["generated_batch"]:
                    phase = "normal"
                    outer_step += 1
            else:
                normal_failures += int(bool(record["outcome"].get("failure")))
                outer_step += 1
            completed += 1
            if completed % settings["checkpoint_every"] == 0:
                checkpoint_now()
        summary = {"status": "complete", "variant": VARIANT, "stop_reason": stop_reason,
                   "physical_executions": completed, "native_generated_executions": generated_count,
                   "generated_task_failures": generated_failures, "normal_task_failures": normal_failures,
                   "invalid_candidates": invalid_total, "refinements": refinement,
                   "distinct_terminal_cells": len(counts), "guidance_gradient_is_zero": True}
        checkpoint_now(complete=True, summary=summary)
    return summary
