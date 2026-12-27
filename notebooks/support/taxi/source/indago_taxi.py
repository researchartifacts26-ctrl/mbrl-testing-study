"""Indago's failure-seeded, saliency-guided hill-climbing variant for Taxi.

Biagiola and Tonella, TOSEM 2024, DOI 10.1145/3631970, Sections 4.1--4.3,
Algorithm 1. The subject is always the supplied frozen greedy Q policy. The
neural network belongs to the tester and learns from actual learning episodes.
"""

from copy import deepcopy

import numpy as np
import torch
from torch import nn

from search_support import (Measured, budget, configuration_features,
                            configuration_neighbors, diagnostic_metrics, history,
                            history_identity, native_failure, restore_torch,
                            save_checkpoint, torch_state)
from study_io import stable_seed


VARIANT = "hc_saliency_failure_seed_Taxi"


def default_settings():
    return {"variant": VARIANT, "filter_fraction": 0.30,
            "hidden_units": 32, "epochs": 100, "batch_size": 64,
            "learning_rate": 0.0003, "validation_fraction": 0.20,
            "test_fraction": 0.10, "search_iterations": 25,
            "neighborhood_size": 10, "checkpoint_every": 25}


def network(hidden):
    return nn.Sequential(nn.Linear(10, hidden), nn.BatchNorm1d(hidden),
                         nn.ReLU(), nn.Linear(hidden, 2)).cpu()


def _probabilities(model, inputs):
    model.eval()
    with torch.no_grad():
        values = torch.softmax(model(torch.as_tensor(inputs, dtype=torch.float32)), dim=1)[:, 1]
    return values.cpu().numpy()


def prepare_data(ctx, settings):
    records = history(ctx)
    cutoff = int(len(records) * settings["filter_fraction"])
    selected = records[cutoff:]
    valid = set(ctx.valid_states)
    if not selected or any(int(r["start_state"]) not in valid for r in selected):
        raise ValueError("Indago requires training starts in the declared reset domain")
    starts = np.asarray([int(r["start_state"]) for r in selected])
    labels = np.asarray([int(r["outcome"]["failure"]) for r in selected], dtype=np.int64)
    rng = np.random.default_rng(stable_seed(ctx.seed, "indago", "data_split"))
    groups = np.asarray(sorted(set(starts.tolist())))
    rng.shuffle(groups)
    if len(groups) < 10:
        raise ValueError("Indago needs at least ten observed start configurations for disjoint splits")
    n_test = max(1, int(len(groups) * settings["test_fraction"]))
    n_val = max(1, int((len(groups) - n_test) * settings["validation_fraction"]))
    test = np.flatnonzero(np.isin(starts, groups[:n_test]))
    validation = np.flatnonzero(np.isin(starts, groups[n_test:n_test + n_val]))
    train = np.flatnonzero(np.isin(starts, groups[n_test + n_val:]))
    if len(np.unique(labels[train])) != 2:
        raise ValueError("The real Indago learning corpus has only one class after filtering/splitting")
    split = {"history_sha256": history_identity(records), "filter_fraction": settings["filter_fraction"],
             "retained_episodes": len(selected), "dropped_episodes": cutoff,
             "train_indices": train.tolist(), "validation_indices": validation.tolist(),
             "test_indices": test.tolist(), "split_unit": "initial_configuration",
             "reason": "Keep repeated configurations out of other surrogate diagnostic splits",
             "train_class_counts": np.bincount(labels[train], minlength=2).tolist(),
             "source": getattr(ctx, "training_provenance", "recorded_DynaQ_learning_history"),
             "fault_evaluation_outcomes_used_for_fitting": False}
    previous = ctx.load("indago/data_split")
    if previous is not None and previous != split:
        raise ValueError("Indago learning data changed under the existing run identity")
    ctx.save("indago/data_split", split)
    return selected, configuration_features(starts), labels, train, validation, test


def fit_predictor(ctx, settings, data):
    records, inputs, labels, train, validation, test = data
    seed = stable_seed(ctx.seed, "indago", "predictor")
    rng = np.random.default_rng(seed)
    saved = ctx.load("indago/predictor_checkpoint")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = network(settings["hidden_units"])
        optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"], foreach=False)
        x = torch.as_tensor(inputs, dtype=torch.float32)
        y = torch.as_tensor(labels, dtype=torch.long)
        counts = np.bincount(labels[train], minlength=2)
        weights = torch.tensor(len(train) / (2 * counts), dtype=torch.float32)
        loss_function = nn.CrossEntropyLoss(weight=weights)
        epoch, best_loss, best = 0, None, None
        losses = []
        if saved is not None:
            restore_torch(model, saved["model"], optimizer)
            rng.bit_generator.state = deepcopy(saved["rng"])
            torch.set_rng_state(torch.tensor(saved["torch_rng"], dtype=torch.uint8))
            epoch, best_loss, best = saved["epoch"], saved["best_loss"], saved["best"]
            losses = saved["losses"]
        while epoch < settings["epochs"]:
            with Measured(ctx, f"indago/fit_epoch_{epoch:03d}", "surrogate_fit"):
                model.train()
                indices = rng.permutation(train)
                total = 0.0
                # Keep every observation; avoid a one-item BatchNorm tail batch.
                batches = min(len(indices) // 2, max(1, int(np.ceil(len(indices) / settings["batch_size"]))))
                for batch in np.array_split(indices, batches):
                    optimizer.zero_grad(set_to_none=True)
                    loss = loss_function(model(x[batch]), y[batch])
                    loss.backward()
                    optimizer.step()
                    total += float(loss.detach()) * len(batch)
                model.eval()
                with torch.no_grad():
                    validation_loss = float(loss_function(model(x[validation]), y[validation]))
                if best_loss is None or validation_loss < best_loss:
                    best_loss = validation_loss
                    best = torch_state(model)
                losses.append({"epoch": epoch + 1, "training_loss": total / len(train),
                               "validation_loss": validation_loss})
            epoch += 1
            if epoch % 5 == 0 or epoch == settings["epochs"]:
                save_checkpoint(ctx, "indago/predictor_checkpoint", {
                    "epoch": epoch, "model": torch_state(model, optimizer),
                    "rng": deepcopy(rng.bit_generator.state),
                    "torch_rng": torch.get_rng_state().tolist(), "best_loss": best_loss,
                    "best": best, "losses": losses})
        restore_torch(model, best)
    model.eval()
    ctx.save("indago/surrogate_diagnostics", {
        "variant": VARIANT, "train": diagnostic_metrics(labels[train], _probabilities(model, inputs[train])),
        "validation": diagnostic_metrics(labels[validation], _probabilities(model, inputs[validation])),
        "held_out": diagnostic_metrics(labels[test], _probabilities(model, inputs[test])),
        "best_validation_loss": best_loss,
        "network": f"10 -> {settings['hidden_units']} BatchNorm ReLU -> 2 softmax",
        "class_weights": (len(train) / (2 * counts)).tolist(),
        "hyperparameters_fixed_before_test_outcomes": True})
    return model


def hill_climb(model, initial_state, valid_states, settings):
    """Algorithm 1; saliency ranks legal one-field neighbors in categorical Taxi."""
    current = int(initial_state)
    queries, movements = 0, []
    current_probability = float(_probabilities(model, configuration_features([current]))[0])
    queries += 1
    for iteration in range(settings["search_iterations"]):
        neighbors = configuration_neighbors(current, valid_states)
        if not neighbors:
            break
        x = torch.tensor(configuration_features([current]), requires_grad=True)
        model.zero_grad(set_to_none=True)
        failure_probability = torch.softmax(model(x), dim=1)[0, 1]
        gradient = torch.autograd.grad(failure_probability, x)[0].detach().numpy()[0]
        inputs = configuration_features(neighbors)
        scores = (inputs - x.detach().numpy()[0]) @ gradient
        order = sorted(range(len(neighbors)), key=lambda i: (-float(scores[i]), neighbors[i]))
        selected = order[:settings["neighborhood_size"]]
        candidates = [current] + [neighbors[i] for i in selected]
        probabilities = np.concatenate(([current_probability], _probabilities(model, inputs[selected])))
        queries += len(selected)
        best = int(np.argmax(probabilities))
        new_state = candidates[best]
        movements.append({"iteration": iteration, "state": current, "selected_state": new_state,
                          "probability": float(probabilities[best]),
                          "evaluated_neighbors": len(selected)})
        # The source retains the current solution on a non-improving iteration.
        # In a finite deterministic neighborhood that is a genuine local optimum.
        if new_state == current:
            break
        current, current_probability = new_state, float(probabilities[best])
    return current, current_probability, queries, movements


def run_indago(ctx):
    settings = {**default_settings(), **ctx.settings}
    if settings["variant"] != VARIANT:
        raise ValueError("This module implements the declared HC-saliency/failure-seed variant")
    if not 0 <= settings["filter_fraction"] < 1:
        raise ValueError("The training-history filter must be a fraction in [0,1)")
    data = prepare_data(ctx, settings)
    model = fit_predictor(ctx, settings, data)
    records = data[0]
    failure_seeds = sorted({int(r["start_state"]) for r in records if r["outcome"]["failure"]})
    if not failure_seeds:
        raise ValueError("Failure-seeded Indago needs observed post-filter training failures")
    rng = np.random.default_rng(stable_seed(ctx.seed, "indago", "search"))
    checkpoint = ctx.load("indago/search_checkpoint")
    completed, failures = 0, 0
    if checkpoint is not None:
        completed, failures = checkpoint["completed"], checkpoint["failures"]
        rng.bit_generator.state = deepcopy(checkpoint["rng"])
    limit = budget(ctx)
    while completed < limit:
        with Measured(ctx, f"indago/search_{completed:05d}", "test_generation"):
            initial = int(rng.choice(failure_seeds))
            state, predicted, queries, moves = hill_climb(model, initial, ctx.valid_states, settings)
        record = ctx.evaluate(f"indago/test_{completed:05d}", state, metadata={
            "variant": VARIANT, "search_seed_state": initial,
            "surrogate_failure_probability": predicted, "surrogate_queries": queries,
            "search_path": moves, "surrogate_probability_is_alarm": False})
        native_failure(ctx, f"indago/verdict_{completed:05d}", record)
        failures += int(bool(record["outcome"].get("failure")))
        completed += 1
        if completed % settings["checkpoint_every"] == 0 or completed == limit:
            save_checkpoint(ctx, "indago/search_checkpoint", {"completed": completed,
                "failures": failures, "rng": deepcopy(rng.bit_generator.state)})
    return {"status": "complete", "variant": VARIANT, "physical_executions": completed,
            "observed_task_failures": failures, "native_unit": "executed_selected_configuration",
            "learning_data": getattr(ctx, "training_provenance", "recorded_DynaQ_learning_history")}
