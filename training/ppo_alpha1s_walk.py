"""
CleanRL PPO Training for UBTech Alpha 1S Omnidirectional Locomotion (16 DOF)
Trains bipedal walking forward, backward, lateral strafing, and steering turns.
Features:
  - Phase-conditioned gait clock + residual RL architecture
  - High-throughput parallel rollouts (tuned for 36-40 Xeon cores)
  - Automatic thread management to prevent CPU contention
  - Checkpointing for model_latest.pt and model_best.pt under checkpoints/walking/
"""

import os
import sys
import time
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.normal import Normal
from torch.utils.tensorboard import SummaryWriter
import gymnasium as gym

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from training.alpha1s_walk_env import Alpha1sWalkEnv


def parse_args():
    parser = argparse.ArgumentParser(description="Alpha 1S 16-DOF PPO Walking & Turning Training")
    parser.add_argument("--exp-name", type=str, default="alpha1s_16dof_walk")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cuda", action="store_true", default=False)
    parser.add_argument("--total-timesteps", type=int, default=200_000_000,
                        help="Overnight training: 200M steps (~14.4 hours on 36 envs for 16h window)")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--num-envs", type=int, default=36,
                        help="Parallel environments. 36 recommended for 40-core Xeon.")
    parser.add_argument("--num-steps", type=int, default=512,
                        help="Steps per env per rollout.")
    parser.add_argument("--anneal-lr", action="store_true", default=True,
                        help="Anneal learning rate linearly down to 1e-5.")
    parser.add_argument("--no-anneal-lr", action="store_false", dest="anneal_lr")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--num-minibatches", type=int, default=8)
    parser.add_argument("--update-epochs", type=int, default=8)
    parser.add_argument("--norm-adv", action="store_true", default=True)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--clip-vloss", action="store_true", default=True)
    parser.add_argument("--ent-coef", type=float, default=0.0003,
                        help="Tuned entropy coefficient for residual exploration (prevents explosion).")
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--target-kl", type=float, default=0.035)
    parser.add_argument("--push-training", action="store_true", default=True)
    parser.add_argument("--no-push-training", action="store_false", dest="push_training")
    parser.add_argument("--domain-rand", action="store_true", default=True)
    parser.add_argument("--no-domain-rand", action="store_false", dest="domain_rand")
    parser.add_argument("--save-freq", type=int, default=50,
                        help="Save model checkpoint every N iterations.")

    args = parser.parse_args()
    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = args.total_timesteps // args.batch_size
    return args


def make_env(env_id, seed, idx, push_training, domain_rand):
    def thunk():
        env = Alpha1sWalkEnv(
            push_training=push_training,
            domain_randomization=domain_rand,
        )
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed + idx)
        return env
    return thunk


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class WalkAgent(nn.Module):
    def __init__(self, envs):
        super().__init__()
        obs_dim = np.prod(envs.single_observation_space.shape)
        act_dim = np.prod(envs.single_action_space.shape)

        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 1), std=1.0),
        )

        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, act_dim), std=0.01),
            nn.Tanh(),
        )

        # Initial std = exp(-1.2) ≈ 0.30 for controlled residual exploration
        self.actor_logstd = nn.Parameter(torch.full((1, act_dim), -1.2))

    def get_value(self, x):
        return self.critic(x)

    def get_action_and_value(self, x, action=None):
        action_mean = self.actor_mean(x)
        # Clamp logstd between -2.2 (std ≈ 0.11) and -0.9 (std ≈ 0.40)
        # Prevents entropy explosion and motor tremors in residual RL!
        clamped_logstd = torch.clamp(self.actor_logstd, -2.2, -0.9)
        action_logstd = clamped_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        probs = Normal(action_mean, action_std)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), self.critic(x)


def train():
    args = parse_args()
    run_name = f"{args.exp_name}__{args.seed}__{int(time.time())}"

    runs_dir = os.path.join(BASE_DIR, "models", "walking", "runs", run_name)
    checkpoints_dir = os.path.join(BASE_DIR, "models", "walking", "checkpoints")
    os.makedirs(runs_dir, exist_ok=True)
    os.makedirs(checkpoints_dir, exist_ok=True)

    writer = SummaryWriter(runs_dir)
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    if device.type == "cpu" and torch.get_num_threads() > 4:
        torch.set_num_threads(4)

    print(f"[*] Alpha 1S Full-Body 16-DOF PPO Walking Training on: {device} (threads: {torch.get_num_threads()})")
    print(f"[*] Parallel Envs: {args.num_envs} | Total Timesteps: {args.total_timesteps:,}")
    print(f"[*] Rollout Steps: {args.num_steps} | Batch Size: {args.batch_size:,} | Iterations: {args.num_iterations:,}")
    print(f"[*] Hyperparams: LR={args.learning_rate} (anneal={args.anneal_lr}) | target_kl={args.target_kl}\n")

    env_fns = [make_env(args.exp_name, args.seed, i, args.push_training, args.domain_rand) for i in range(args.num_envs)]
    envs = gym.vector.AsyncVectorEnv(env_fns) if args.num_envs > 1 else gym.vector.SyncVectorEnv(env_fns)

    agent = WalkAgent(envs).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    obs_buf  = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
    actions  = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards  = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones    = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values   = torch.zeros((args.num_steps, args.num_envs)).to(device)

    global_step = 0
    start_time = time.time()
    next_obs = torch.as_tensor(envs.reset(seed=args.seed)[0], dtype=torch.float32, device=device)
    next_done = torch.zeros(args.num_envs, device=device)

    best_mean_reward = -float("inf")

    for iteration in range(1, args.num_iterations + 1):
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            lrnow = frac * (args.learning_rate - 1e-5) + 1e-5
            optimizer.param_groups[0]["lr"] = lrnow

        for step in range(args.num_steps):
            global_step += args.num_envs
            obs_buf[step] = next_obs
            dones[step]   = next_done

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step]   = value.flatten()
            actions[step]  = action
            logprobs[step] = logprob

            raw_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
            next_done = torch.tensor(np.logical_or(terminations, truncations), dtype=torch.float32, device=device)
            rewards[step] = torch.tensor(reward, dtype=torch.float32, device=device)
            next_obs = torch.as_tensor(raw_obs, dtype=torch.float32, device=device)

            # Modern Gymnasium VectorEnv episodic statistics logging
            if "episode" in infos:
                for idx, has_ep in enumerate(infos["_episode"]):
                    if has_ep:
                        writer.add_scalar("charts/episodic_return", float(infos["episode"]["r"][idx]), global_step)
                        writer.add_scalar("charts/episodic_length", int(infos["episode"]["l"][idx]), global_step)
                        if "roll_deg" in infos and infos["_roll_deg"][idx]:
                            writer.add_scalar("charts/roll_deg", float(infos["roll_deg"][idx]), global_step)
                        if "pitch_deg" in infos and infos["_pitch_deg"][idx]:
                            writer.add_scalar("charts/pitch_deg", float(infos["pitch_deg"][idx]), global_step)
                        if "v_forward" in infos and infos["_v_forward"][idx]:
                            writer.add_scalar("charts/v_forward", float(infos["v_forward"][idx]), global_step)
                        if "clearance_cm" in infos and infos["_clearance_cm"][idx]:
                            writer.add_scalar("charts/clearance_cm", float(infos["clearance_cm"][idx]), global_step)
                        if "foot_slip_vel" in infos and infos["_foot_slip_vel"][idx]:
                            writer.add_scalar("charts/foot_slip_vel", float(infos["foot_slip_vel"][idx]), global_step)
            elif "final_info" in infos:
                for info in infos["final_info"]:
                    if info and "episode" in info:
                        writer.add_scalar("charts/episodic_return", info["episode"]["r"], global_step)
                        writer.add_scalar("charts/episodic_length", info["episode"]["l"], global_step)
                        for k in ["roll_deg", "pitch_deg", "v_forward", "clearance_cm", "foot_slip_vel"]:
                            if k in info:
                                writer.add_scalar(f"charts/{k}", float(info[k]), global_step)

        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                nextnonterminal = 1.0 - (next_done if t == args.num_steps - 1 else dones[t + 1])
                nextvalues = next_value if t == args.num_steps - 1 else values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values

        b_obs        = obs_buf.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs   = logprobs.reshape(-1)
        b_actions    = actions.reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns    = returns.reshape(-1)
        b_values     = values.reshape(-1)

        b_inds = np.arange(args.batch_size)
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                mb_inds = b_inds[start:start + args.minibatch_size]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], b_actions[mb_inds])
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean()

                mb_adv = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss = torch.max(
                    -mb_adv * ratio,
                    -mb_adv * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                ).mean()

                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss = 0.5 * torch.max(
                        (newvalue - b_returns[mb_inds])**2,
                        (b_values[mb_inds] + torch.clamp(newvalue - b_values[mb_inds], -args.clip_coef, args.clip_coef) - b_returns[mb_inds])**2
                    ).mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds])**2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        fps = int(global_step / (time.time() - start_time))
        logstd_val = agent.actor_logstd.mean().item()
        std_val = float(np.exp(logstd_val))
        mean_ret = rewards.sum(dim=0).mean().item()

        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        writer.add_scalar("charts/action_std", std_val, global_step)
        writer.add_scalar("charts/SPS", fps, global_step)

        if iteration % 5 == 0 or iteration == 1:
            print(f"[Iter {iteration:4d}/{args.num_iterations}] Step: {global_step:8d} | FPS: {fps:5d} | "
                  f"LR: {optimizer.param_groups[0]['lr']:.2e} | Reward: {mean_ret:7.1f} | "
                  f"VLoss: {v_loss.item():.3f} | KL: {approx_kl.item():.4f} | Std: {std_val:.3f}")

        # Save checkpoints
        if iteration % args.save_freq == 0 or iteration == args.num_iterations:
            model_path = os.path.join(checkpoints_dir, "model_latest.pt")
            torch.save(agent.state_dict(), model_path)

            if mean_ret > best_mean_reward:
                best_mean_reward = mean_ret
                best_model_path = os.path.join(checkpoints_dir, "model_best.pt")
                torch.save(agent.state_dict(), best_model_path)
                print(f"[*] New best reward ({best_mean_reward:.1f})! Saved model_best.pt")
            else:
                print(f"[*] Checkpoint saved (Std: {std_val:.3f})")

    envs.close()
    writer.close()
    print("\n[SUCCESS] Walking training finished successfully!")


if __name__ == "__main__":
    train()
