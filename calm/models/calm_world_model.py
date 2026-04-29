"""Causally-aware latent world model used by CALM.

This module is intentionally lightweight so that it can be plugged into the
original off-policy training pipeline.  It implements the core CALM components:
latent state z_t, mechanism-level causal context C_t, prior/posterior matching,
and observation/reward/discount prediction heads.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CALMWorldModel(nn.Module):
    """A compact RSSM-style world model for off-policy MARL batches.

    The implementation operates on one-step replay samples rather than full
    sequences.  It still follows the CALM objective: posterior encoding from the
    observed state, prior prediction from history/context surrogate, causal
    context inference, and predictive heads.
    """

    def __init__(self, obs_dim, act_dim, latent_dim=64, causal_dim=32, hidden_dim=256):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.latent_dim = latent_dim
        self.causal_dim = causal_dim

        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.post_mu = nn.Linear(hidden_dim, latent_dim)
        self.post_logvar = nn.Linear(hidden_dim, latent_dim)

        self.causal_encoder = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, causal_dim),
            nn.Tanh(),
        )

        self.prior_net = nn.Sequential(
            nn.Linear(obs_dim + act_dim + causal_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.prior_mu = nn.Linear(hidden_dim, latent_dim)
        self.prior_logvar = nn.Linear(hidden_dim, latent_dim)

        self.obs_head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, obs_dim),
        )
        self.reward_head = nn.Sequential(
            nn.Linear(latent_dim + causal_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.discount_head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    @staticmethod
    def _sample(mu, logvar):
        std = torch.exp(0.5 * logvar.clamp(-10.0, 2.0))
        return mu + torch.randn_like(std) * std

    @staticmethod
    def _kl_normal(mu_q, logvar_q, mu_p, logvar_p):
        logvar_q = logvar_q.clamp(-10.0, 2.0)
        logvar_p = logvar_p.clamp(-10.0, 2.0)
        return 0.5 * (
            logvar_p - logvar_q
            + (torch.exp(logvar_q) + (mu_q - mu_p).pow(2)) / torch.exp(logvar_p)
            - 1.0
        ).sum(dim=-1).mean()

    def infer(self, share_obs, joint_actions):
        """Return latent posterior sample z_t and causal context C_t."""
        enc = self.encoder(share_obs)
        post_mu = self.post_mu(enc)
        post_logvar = self.post_logvar(enc)
        z = self._sample(post_mu, post_logvar)
        c = self.causal_encoder(torch.cat([share_obs, joint_actions], dim=-1))
        return z, c

    def forward(self, share_obs, joint_actions):
        c = self.causal_encoder(torch.cat([share_obs, joint_actions], dim=-1))

        enc = self.encoder(share_obs)
        post_mu = self.post_mu(enc)
        post_logvar = self.post_logvar(enc)
        z = self._sample(post_mu, post_logvar)

        prior_h = self.prior_net(torch.cat([share_obs, joint_actions, c], dim=-1))
        prior_mu = self.prior_mu(prior_h)
        prior_logvar = self.prior_logvar(prior_h)

        obs_hat = self.obs_head(z)
        reward_hat = self.reward_head(torch.cat([z, c], dim=-1))
        gamma_hat = torch.sigmoid(self.discount_head(z))

        return {
            "z": z,
            "c": c,
            "post_mu": post_mu,
            "post_logvar": post_logvar,
            "prior_mu": prior_mu,
            "prior_logvar": prior_logvar,
            "obs_hat": obs_hat,
            "reward_hat": reward_hat,
            "gamma_hat": gamma_hat,
        }

    def loss(self, share_obs, joint_actions, reward, gamma=None):
        out = self.forward(share_obs, joint_actions)
        pred_obs = F.mse_loss(out["obs_hat"], share_obs)
        pred_reward = F.mse_loss(out["reward_hat"], reward)
        if gamma is None:
            pred_gamma = torch.zeros((), device=share_obs.device)
        else:
            pred_gamma = F.mse_loss(out["gamma_hat"], gamma)

        dyn_kl = self._kl_normal(
            out["post_mu"].detach(), out["post_logvar"].detach(),
            out["prior_mu"], out["prior_logvar"]
        )
        rep_kl = self._kl_normal(
            out["post_mu"], out["post_logvar"],
            out["prior_mu"].detach(), out["prior_logvar"].detach()
        )
        # free-nats style lower bound following the paper description
        dyn_kl = torch.maximum(dyn_kl, torch.ones_like(dyn_kl))
        rep_kl = torch.maximum(rep_kl, torch.ones_like(rep_kl))
        total = pred_obs + pred_reward + pred_gamma + dyn_kl + rep_kl
        return total, {
            "world_loss": total.detach(),
            "pred_obs": pred_obs.detach(),
            "pred_reward": pred_reward.detach(),
            "pred_gamma": pred_gamma.detach() if torch.is_tensor(pred_gamma) else pred_gamma,
            "dyn_kl": dyn_kl.detach(),
            "rep_kl": rep_kl.detach(),
        }, out
