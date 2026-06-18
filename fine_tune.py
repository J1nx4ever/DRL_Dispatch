import argparse
import threading
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.monitor import Monitor

import serve


SCENARIO_HELP = {
    "a": "same observation/action spaces; continue training with the original or slightly smaller learning rate",
    "b": "same spaces but changed physics/reward; continue training with a much smaller learning rate",
    "c": "changed observation/action spaces; create a new model and partially transfer compatible weights",
}


def resolve_model_path(model_name):
    candidates = [
        Path(model_name),
        Path(f"{model_name}.zip"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError(
        "Base model not found. Checked: "
        + ", ".join(str(candidate) for candidate in candidates)
    )


def make_env():
    return Monitor(serve.AnyLogicEnv())


def make_fresh_model(env, learning_rate):
    return serve.DebugPPO(
        "MlpPolicy",
        env,
        n_steps=int(serve.PPO_CONFIG["n_steps"]),
        batch_size=int(serve.PPO_CONFIG["batch_size"]),
        n_epochs=int(serve.PPO_CONFIG["n_epochs"]),
        gamma=float(serve.PPO_CONFIG["gamma"]),
        gae_lambda=float(serve.PPO_CONFIG["gae_lambda"]),
        learning_rate=float(learning_rate),
        ent_coef=float(serve.PPO_CONFIG["ent_coef"]),
        verbose=int(serve.PPO_CONFIG["verbose"]),
        tensorboard_log=serve.TRAINING_CONFIG["tensorboard_log"],
        device=serve.TRAINING_CONFIG["device"],
        print_update_stats=bool(serve.PPO_CONFIG["print_update_stats"]),
    )


def spaces_match(model, env):
    return (
        model.observation_space == env.observation_space
        and model.action_space == env.action_space
    )


def infer_scenario(requested, model, env):
    if requested in {"a", "b", "c"}:
        return requested
    return "a" if spaces_match(model, env) else "c"


def get_base_learning_rate(scale):
    return float(serve.PPO_CONFIG["learning_rate"]) * float(scale)


def copy_tensor_with_overlap(target_tensor, source_tensor):
    copied = torch.zeros_like(target_tensor)
    slices = tuple(
        slice(0, min(target_size, source_size))
        for target_size, source_size in zip(target_tensor.shape, source_tensor.shape)
    )
    copied[slices] = source_tensor[slices].to(copied.device)
    return copied


def transfer_policy_weights(source_model, target_model):
    source_state = source_model.policy.state_dict()
    target_state = target_model.policy.state_dict()
    transferred = []
    partially_transferred = []

    for name, target_tensor in target_state.items():
        source_tensor = source_state.get(name)
        if source_tensor is None:
            continue

        if source_tensor.shape == target_tensor.shape:
            target_state[name] = source_tensor.detach().clone().to(target_tensor.device)
            transferred.append(name)
        elif source_tensor.ndim == target_tensor.ndim:
            target_state[name] = copy_tensor_with_overlap(target_tensor, source_tensor.detach())
            partially_transferred.append(
                f"{name}: {tuple(source_tensor.shape)} -> {tuple(target_tensor.shape)}"
            )

    target_model.policy.load_state_dict(target_state)
    return transferred, partially_transferred


def set_learning_rate(model, learning_rate):
    model.lr_schedule = lambda _: learning_rate
    for group in model.policy.optimizer.param_groups:
        group["lr"] = learning_rate


def freeze_mlp_hidden_layers(model):
    frozen_names = []
    for name, param in model.policy.named_parameters():
        if name.startswith("mlp_extractor."):
            param.requires_grad = False
            frozen_names.append(name)
    return frozen_names


def unfreeze_all_policy_layers(model):
    for param in model.policy.parameters():
        param.requires_grad = True


class UnfreezeCallback(BaseCallback):
    def __init__(self, model, unfreeze_after_steps, verbose=0):
        super().__init__(verbose)
        self.model_ref = model
        self.unfreeze_after_steps = int(unfreeze_after_steps)
        self.unfrozen = False

    def _on_step(self):
        if (
            not self.unfrozen
            and self.unfreeze_after_steps > 0
            and self.num_timesteps >= self.unfreeze_after_steps
        ):
            unfreeze_all_policy_layers(self.model_ref)
            self.unfrozen = True
            print(f"[FineTune] Unfroze all policy layers at step {self.num_timesteps}.")
        return True


def build_callbacks(model, freeze_steps):
    callbacks = [
        serve.StepPrintCallback(print_freq=int(serve.CALLBACK_CONFIG["step_print_freq"])),
        serve.RewardTensorboardCallback(),
    ]
    if freeze_steps > 0:
        callbacks.append(UnfreezeCallback(model, freeze_steps))
    return CallbackList(callbacks)


def load_or_transfer_model(base_model_path, env, scenario, learning_rate, freeze_steps):
    if scenario in {"a", "b"}:
        model = serve.DebugPPO.load(
            base_model_path,
            env=env,
            device=serve.TRAINING_CONFIG["device"],
            print_update_stats=bool(serve.PPO_CONFIG["print_update_stats"]),
        )
        set_learning_rate(model, learning_rate)
        return model

    source_model = serve.DebugPPO.load(
        base_model_path,
        device=serve.TRAINING_CONFIG["device"],
        print_update_stats=False,
    )
    model = make_fresh_model(env, learning_rate)
    transferred, partially_transferred = transfer_policy_weights(source_model, model)

    print(f"[FineTune] Fully transferred tensors: {len(transferred)}")
    if partially_transferred:
        print("[FineTune] Partially transferred tensors:")
        for item in partially_transferred:
            print(f"  {item}")

    if freeze_steps > 0:
        frozen_names = freeze_mlp_hidden_layers(model)
        print(f"[FineTune] Frozen MLP tensors before warmup: {len(frozen_names)}")

    return model


def parse_args():
    parser = argparse.ArgumentParser(
        description="Continue training or fine-tune a PPO dispatch model on a changed mine environment."
    )
    parser.add_argument(
        "--base-model",
        default=serve.TRAINING_CONFIG["model_name"],
        help="Existing model path or model name without .zip.",
    )
    parser.add_argument(
        "--output-model",
        default=f"{serve.TRAINING_CONFIG['model_name']}_finetuned",
        help="Output model path or model name without .zip.",
    )
    parser.add_argument(
        "--scenario",
        choices=["auto", "a", "b", "c"],
        default="auto",
        help="a=same env parameters, b=same spaces but changed reward/physics, c=changed obs/action space.",
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=int(serve.TRAINING_CONFIG["total_timesteps"]),
        help="Fine-tuning timesteps.",
    )
    parser.add_argument(
        "--lr-scale-a",
        type=float,
        default=0.5,
        help="Learning-rate multiplier for scenario A.",
    )
    parser.add_argument(
        "--lr-scale-b",
        type=float,
        default=0.1,
        help="Learning-rate multiplier for scenario B.",
    )
    parser.add_argument(
        "--lr-scale-c",
        type=float,
        default=0.1,
        help="Learning-rate multiplier for scenario C.",
    )
    parser.add_argument(
        "--freeze-steps",
        type=int,
        default=0,
        help="For scenario C, freeze transferred MLP layers for this many env steps before unfreezing.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    base_model_path = resolve_model_path(args.base_model)

    if serve.REWARD_MODE not in serve.REWARD_FUNCTIONS:
        raise ValueError(f"Unknown REWARD_MODE: {serve.REWARD_MODE}")

    print("[FineTune] Starting transfer/fine-tuning run")
    print(f"[Config] Loaded from: {serve.CONFIG_PATH}")
    print(f"[FineTune] Base model: {base_model_path}")
    print(f"[FineTune] Output model: {args.output_model}")
    print(f"[FineTune] Reward mode: {serve.REWARD_MODE}")

    grpc_thread = threading.Thread(target=serve.serve_grpc, daemon=True)
    grpc_thread.start()

    env = make_env()
    probe_model = serve.DebugPPO.load(
        base_model_path,
        device=serve.TRAINING_CONFIG["device"],
        print_update_stats=False,
    )
    scenario = infer_scenario(args.scenario, probe_model, env)

    lr_scale = {
        "a": args.lr_scale_a,
        "b": args.lr_scale_b,
        "c": args.lr_scale_c,
    }[scenario]
    learning_rate = get_base_learning_rate(lr_scale)

    print(f"[FineTune] Scenario {scenario.upper()}: {SCENARIO_HELP[scenario]}")
    print(f"[FineTune] old obs/action: {probe_model.observation_space} / {probe_model.action_space}")
    print(f"[FineTune] new obs/action: {env.observation_space} / {env.action_space}")
    print(f"[FineTune] learning_rate={learning_rate:g} (scale={lr_scale:g})")

    del probe_model

    model = load_or_transfer_model(
        base_model_path=base_model_path,
        env=env,
        scenario=scenario,
        learning_rate=learning_rate,
        freeze_steps=args.freeze_steps if scenario == "c" else 0,
    )

    callback = build_callbacks(
        model=model,
        freeze_steps=args.freeze_steps if scenario == "c" else 0,
    )

    print("[FineTune] Ready. Start the AnyLogic simulation for the new mine environment.")
    model.learn(
        total_timesteps=int(args.total_timesteps),
        callback=callback,
        tb_log_name=f"{serve.TRAINING_CONFIG['tb_log_name']}_finetune_{scenario}",
        reset_num_timesteps=False,
    )

    model.save(args.output_model)
    env.close()
    print(f"[FineTune] Finished. Model saved as {args.output_model}.")


if __name__ == "__main__":
    main()
