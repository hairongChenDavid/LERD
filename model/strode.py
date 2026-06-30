import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# ======================================================================
# Constants
# ======================================================================
ODE1_STEPS = 10  # Euler sub-steps
N_COMP = 3  # Number of mixture components
MC_KL_SAMPLES = 50  # Monte-Carlo samples for KL
EPS = 1e-9  # Numerical stability constant
kl_weight = 1e-9
var_weight = 2e-9
# TODO: New Hyperparameter
ODE2_EPS = 0.1
kl2_weight = 1e-9


# ======================================================================
# 1. Signed-constrained Linear (fix weight update issues)
# ======================================================================
class NonnegativeLinear(nn.Linear):
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        # Make weight non-negative at initialization
        self.weight.data.abs_()
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / np.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, input):
        self.weight.data.clamp_(0.0)
        return F.linear(input, self.weight, self.bias)


class NonpositiveLinear(nn.Linear):
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        # Make weight non-positive at initialization
        self.weight.data.abs_()
        self.weight.data.mul_(-1.0)
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / np.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, input):
        self.weight.data.clamp_(max=0.0)
        return F.linear(input, self.weight, self.bias)


# ======================================================================
# 2. FullNN_bigphi / smallphi (fix output dimensions and math logic)
# ======================================================================
class FullNN_bigphi(nn.Module):
    def __init__(self, h_dim, time_dim=64, n_full_layers=2, n_components=3):
        super(FullNN_bigphi, self).__init__()
        self.time_dim = time_dim
        self.n_full_layers = n_full_layers
        self.n_components = n_components

        self.linear_time = NonpositiveLinear(1, time_dim, bias=False)
        self.linear_time_layers = nn.ModuleList([
            NonpositiveLinear(time_dim, time_dim, bias=False)
            for _ in range(n_full_layers - 1)
        ])
        self.final_time_layer = NonpositiveLinear(time_dim, time_dim, bias=False)

        self.dense_p = NonpositiveLinear(h_dim, time_dim, bias=False)
        self.linear_p_layers = nn.ModuleList([
            NonpositiveLinear(time_dim, time_dim, bias=False)
            for _ in range(n_full_layers - 1)
        ])
        self.final_p_layer = NonpositiveLinear(time_dim, time_dim, bias=False)

        # Mixture distribution weights, means, and variances.
        self.weights_layer = nn.Linear(time_dim, n_components)
        self.means_layer = nn.Linear(time_dim, n_components)
        self.vars_layer = nn.Linear(time_dim, n_components)

    # TODO
    def mixture_lognormal_expectation(self, w, m, v):
        """
        Differentiable expectation of a LogNormal mixture:
        sum_k w_k * exp(m_k + 0.5 * v_k).
        The expectation is differentiable with respect to w/m/v, and therefore
        also with respect to input_x when w/m/v are generated from input_x.
        """
        w = torch.clamp(w, min=1e-12)
        w = w / w.sum(dim=-1, keepdim=True)
        v = torch.clamp(v, min=1e-12)
        comp_mean = torch.exp(m + 0.5 * v)
        return (w * comp_mean).sum(dim=-1, keepdim=True)  # shape [..., 1]

    def forward(self, input_x, input_rnn, mode='train'):
        hidden_x = self.linear_time(input_x)
        for i in range(self.n_full_layers - 1):
            hidden_x = self.linear_time_layers[i](hidden_x)
            hidden_x = torch.tanh(hidden_x)
        hidden_x = self.final_time_layer(hidden_x)

        hidden_p = self.dense_p(input_rnn)
        for i in range(self.n_full_layers - 1):
            hidden_p = self.linear_p_layers[i](hidden_p)
            hidden_p = torch.tanh(hidden_p)
        hidden_p = self.final_p_layer(hidden_p)

        hidden = hidden_x + hidden_p
        hidden = torch.tanh(hidden)

        weights = F.softmax(self.weights_layer(hidden), dim=-1)
        means = self.means_layer(hidden)
        vars = F.softplus(self.vars_layer(hidden)) + 1e-6  # avoid zero variance

        integral = self.mixture_lognormal_expectation(weights, means, vars) + input_x.detach()

        if mode == 'train':
            derivative = torch.autograd.grad(
                integral, input_x, torch.ones_like(integral), create_graph=True)[0]
        else:
            derivative = torch.ones_like(integral)

        return weights, means, vars, integral, derivative


# Define FullNN_smallphi for prior modeling
class FullNN_smallphi(nn.Module):
    def __init__(self, h_dim, time_dim=64, n_full_layers=2, n_components=3):
        super(FullNN_smallphi, self).__init__()
        self.time_dim = time_dim
        self.n_full_layers = n_full_layers
        self.n_components = n_components

        self.linear_time = NonnegativeLinear(1, time_dim)
        self.linear_time_layers = nn.ModuleList([
            NonnegativeLinear(time_dim, time_dim)
            for _ in range(n_full_layers - 1)
        ])
        self.final_time_layer = NonnegativeLinear(time_dim, time_dim)

        self.dense_p = NonnegativeLinear(h_dim, time_dim)
        self.linear_p_layers = nn.ModuleList([
            NonnegativeLinear(time_dim, time_dim)
            for _ in range(n_full_layers - 1)
        ])
        self.final_p_layer = NonnegativeLinear(time_dim, time_dim)

        # Mixture distribution weights, means, and variances.
        self.weights_layer = nn.Linear(time_dim, n_components)
        self.means_layer = nn.Linear(time_dim, n_components)
        self.vars_layer = nn.Linear(time_dim, n_components)

    # TODO
    def mixture_lognormal_expectation(self, w, m, v):
        """
        Differentiable expectation of a LogNormal mixture:
        sum_k w_k * exp(m_k + 0.5 * v_k).
        The expectation is differentiable with respect to w/m/v, and therefore
        also with respect to input_x when w/m/v are generated from input_x.
        """
        w = torch.clamp(w, min=1e-12)
        w = w / w.sum(dim=-1, keepdim=True)
        v = torch.clamp(v, min=1e-12)
        comp_mean = torch.exp(m + 0.5 * v)
        return (w * comp_mean).sum(dim=-1, keepdim=True)  # shape [..., 1]

    def forward(self, input_x, input_rnn, mode='train'):
        hidden_x = self.linear_time(input_x)
        for i in range(self.n_full_layers - 1):
            hidden_x = self.linear_time_layers[i](hidden_x)
            hidden_x = torch.tanh(hidden_x)
        hidden_x = self.final_time_layer(hidden_x)

        hidden_p = self.dense_p(input_rnn)
        for i in range(self.n_full_layers - 1):
            hidden_p = self.linear_p_layers[i](hidden_p)
            hidden_p = torch.tanh(hidden_p)
        hidden_p = self.final_p_layer(hidden_p)

        hidden = hidden_x + hidden_p
        hidden = torch.tanh(hidden)

        weights = F.softmax(self.weights_layer(hidden), dim=-1)
        means = self.means_layer(hidden)
        vars = F.softplus(self.vars_layer(hidden)) + 1e-6

        integral = self.mixture_lognormal_expectation(weights, means, vars) + input_x.detach()

        if mode == 'train':
            derivative = torch.autograd.grad(
                integral, input_x, torch.ones_like(integral), create_graph=True)[0]
        else:
            derivative = torch.ones_like(integral)

        return weights, means, vars, integral, derivative


# ======================================================================
# 3. ODE part (improve numerical stability)
# ======================================================================
def _mlp(in_d, out_d, hidden=64, nlayers=2):
    """Create MLP network"""
    layers = [nn.Linear(in_d, hidden), nn.Tanh()]
    for _ in range(nlayers - 1):
        layers += [nn.Linear(hidden, hidden), nn.Tanh()]
    layers += [nn.Linear(hidden, out_d)]
    return nn.Sequential(*layers)


class ODEFunc(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = _mlp(dim, dim)
        # Residual connection for stability
        self.residual_weight = nn.Parameter(torch.tensor(0.1))

    def forward(self, t, y):
        """
        ODE function: dy/dt = f(y)
        Add residual connection and improve numerical stability
        """
        dy = self.net(y)
        return dy + self.residual_weight * y


class EulerParallel(nn.Module):
    def __init__(self, func, steps=ODE1_STEPS):
        super().__init__()
        self.func = func
        self.steps = steps

    def forward(self, y0, tseq):
        """
        Parallel Euler method for solving ODE
        y0: [N, 1, d] initial state
        tseq: [N, 2] time interval [t_start, t_end]
        """
        device = y0.device
        dt = (tseq[:, 1:2] - tseq[:, :1]) / self.steps
        t_current = tseq[:, :1]
        y = y0

        for step in range(self.steps):
            dydt = self.func(t_current, y)
            y = y + dydt * dt.unsqueeze(-1)
            t_current = t_current + dt
            if torch.isnan(y).any() or torch.isinf(y).any():
                print(f"Warning: NaN/Inf detected at step {step}")
                break

        return y


# ======================================================================
# 4. Monte-Carlo KL Divergence (improve numerical stability)
# ======================================================================
class KLsolver(nn.Module):
    def __init__(self, n_samples=MC_KL_SAMPLES):
        super().__init__()
        self.n_samples = n_samples

    @staticmethod
    def _log_mix_logN(x, w, m, v):
        """
        Compute log-density of log-normal mixture
        x: [..., 1] sample
        w, m, v: [..., K] weights, means, variances
        """
        eps = EPS
        x = torch.clamp(x, min=eps)
        log_x = torch.log(x)
        log_prob = (-log_x
                    - 0.5 * torch.log(2 * math.pi * v)
                    - (log_x - m) ** 2 / (2 * v))
        weighted_log_prob = torch.log(w + eps) + log_prob
        return torch.logsumexp(weighted_log_prob, dim=-1)

    def forward(self, w1, m1, v1, w2, m2, v2):
        """
        Compute KL divergence between two log-normal mixtures
        """
        device = w1.device
        N, K = w1.shape
        eps = EPS

        w1 = torch.clamp(w1, min=eps)
        w1 = w1 / w1.sum(dim=-1, keepdim=True)
        w2 = torch.clamp(w2, min=eps)
        w2 = w2 / w2.sum(dim=-1, keepdim=True)

        m1 = torch.nan_to_num(m1, nan=0.0)
        m2 = torch.nan_to_num(m2, nan=0.0)
        v1 = torch.clamp(v1, min=eps)
        v2 = torch.clamp(v2, min=eps)

        kl_sum = 0.0
        for _ in range(self.n_samples):
            component_idx = torch.multinomial(w1, 1).squeeze(-1)
            selected_m = m1.gather(1, component_idx.unsqueeze(-1)).squeeze(-1)
            selected_v = v1.gather(1, component_idx.unsqueeze(-1)).squeeze(-1)
            noise = torch.randn(N, device=device)
            log_sample = selected_m + torch.sqrt(selected_v) * noise
            sample = torch.exp(log_sample).unsqueeze(-1)
            log_p1 = self._log_mix_logN(sample, w1, m1, v1)
            log_p2 = self._log_mix_logN(sample, w2, m2, v2)
            kl_sum += (log_p1 - log_p2).mean()

        return kl_sum / self.n_samples

# TODO: KL of pt & qt
class DiffeqSolver_KL(nn.Module):
    def __init__(self, device, c=1.000001, y0=0.):
        super().__init__()
        self.device = device
        self.epsilons = ODE2_EPS  # Step size, e.g. 0.1.
        self.c = c
        self.y0 = y0

    def forward(self, b_phi_zt_deriv, s_phi_zt, s_phi_zt_deriv):
        # Keep dtype and device consistent.
        dev, dt = b_phi_zt_deriv.device, b_phi_zt_deriv.dtype
        eps = torch.tensor(self.epsilons, device=dev, dtype=dt)

        # 1) Numerical cleanup and stabilization.
        b_d = torch.nan_to_num(b_phi_zt_deriv, nan=0.0, posinf=0.0, neginf=0.0)
        s_d = torch.nan_to_num(s_phi_zt_deriv, nan=0.0, posinf=0.0, neginf=0.0)
        s_z = torch.nan_to_num(s_phi_zt,       nan=0.0, posinf=0.0, neginf=0.0)

        # big phi expects derivative < 0; small phi expects derivative > 0.
        # Using .abs() would relax monotonicity, but would deviate from the derivation.
        log_b = torch.log(torch.clamp(-b_d, min=1e-6))   # log(-b')
        log_s = torch.log(torch.clamp( s_d, min=1e-6))   # log( s')
        K = s_z + log_b - log_s

        # 2) Construct m in (-1, 0), guarding the nested logarithms.
        n_steps = max(2, int((1.0 / self.epsilons)))
        m = torch.linspace(-1.0 + self.epsilons, -self.epsilons, steps=n_steps,
                           device=dev, dtype=dt).view(1, 1, -1)  # [1,1,Tm]
        log_neg_m = torch.log(torch.clamp(-m, min=1e-6))                     # log(-m)
        log_log_neg_m = torch.log(torch.clamp(-log_neg_m, min=1e-6))         # log(-log(-m))

        # 3) Vectorized gm(m), aligned to [B*L, 1, Tm] or broadcastable shapes.
        # b_d and K are usually [N, 1]; lift them to [N, 1, 1] for multiplication by m.
        b_d_ = b_d.unsqueeze(-1)
        K_   = K.unsqueeze(-1)

        gm = -b_d_ / (m * log_neg_m) * (K_ - log_log_neg_m)                  # Guarded Eq. (28).
        gm = torch.nan_to_num(gm, nan=0.0, posinf=0.0, neginf=0.0)

        # 4) Approximate integral: y0 + sum(gm * dt).
        y0 = torch.tensor(self.y0, device=dev, dtype=dt)
        y = y0 + (gm * eps).sum(dim=-1)                                       # [N,1]

        # 5) Stable approximation for the remaining terms.
        # Use the last two steps as a finite-difference approximation when available.
        if n_steps >= 2:
            first_item = y                                                   # Integral up to m near -eps.
            # Approximate G(m) - G(m-eps) from the final two gm values.
            second_item = (gm[..., -2] - gm[..., -1]) * eps
            loss = first_item + second_item
        else:
            loss = y

        return loss


# ======================================================================
# 5. STRODE Main Model (fix dimensional issues and mathematical logic)
# ======================================================================


class STRODE(nn.Module):
    """
    Stochastic Time-based Regularized ODE model
    """

    def __init__(self, input_dim=32, h_dim=32, t_dim=16, n_layers=2,
                 n_comp=N_COMP, device=None):
        super().__init__()
        self.device = device or torch.device('cpu')
        self.input_dim = input_dim
        self.h_dim = h_dim
        self.n_comp = n_comp
        self.t_dim = t_dim

        self.bigphi = FullNN_bigphi(input_dim, t_dim, n_layers, n_comp)
        self.smallphi = FullNN_smallphi(input_dim, t_dim, n_layers, n_comp)
        self.ode_solver = EulerParallel(ODEFunc(h_dim))
        self.feat_to_hidden = nn.Linear(input_dim, h_dim)
        self.hidden_to_output = nn.Linear(h_dim, input_dim)
        self.kl_solver = KLsolver()
        # TODO
        self.ode_solver_loss = DiffeqSolver_KL(device=self.device)

    @staticmethod
    def _sample_from_mixture(w, m, v, deterministic=False):
        eps = EPS
        w = torch.clamp(w, min=eps)
        w = w / w.sum(dim=-1, keepdim=True)
        v = torch.clamp(v, min=eps)

        if deterministic:
            expected_values = torch.exp(m + v / 2)
            samples = (w * expected_values).sum(dim=-1, keepdim=True)
        else:
            batch_size = w.shape[0]
            component_idx = torch.multinomial(w, 1).squeeze(-1)
            selected_m = m.gather(1, component_idx.unsqueeze(-1)).squeeze(-1)
            selected_v = v.gather(1, component_idx.unsqueeze(-1)).squeeze(-1)
            noise = torch.randn_like(selected_m)
            log_samples = selected_m + torch.sqrt(selected_v) * noise
            samples = torch.exp(log_samples).unsqueeze(-1)

        return samples

    def forward(self, feat_in, target=None, mode='train'):
        """
        Forward pass
        Input: feat_in [B, 19, 1, 32]
               target  [B, 19, 32] (for example, an autoencoding reconstruction target)
        Output: zt [B, 19, 32], total_loss
        """
        B, C, _, L = feat_in.shape
        device = feat_in.device

        features = feat_in.squeeze(2)
        base_time = torch.zeros(B, C, 1, device=device)
        N = B * C
        features_flat = features.reshape(N, L)
        base_flat = base_time.reshape(N, 1)
        base_flat = base_flat.detach().requires_grad_(True)

        w1, m1, v1, integral1, derivative1 = self.bigphi(base_flat, features_flat, mode)
        w2, m2, v2, integral2, derivative2 = self.smallphi(base_flat, features_flat, mode)

        if mode == 'train':
            kl2_loss = self.ode_solver_loss(derivative1, integral2, derivative2).mean()
        else:
            kl2_loss = 0

        is_deterministic = (mode != 'train')
        time_samples_1 = self._sample_from_mixture(w1, m1, v1, is_deterministic)
        time_samples_2 = self._sample_from_mixture(w2, m2, v2, is_deterministic)

        t1 = time_samples_1.reshape(B, C, 1)
        t2 = time_samples_2.reshape(B, C, 1)
        t_start = torch.min(t1, t2)
        t_end = torch.max(t1, t2) + 0.01

        hidden_states = self.feat_to_hidden(features)
        y0 = hidden_states.reshape(N, 1, self.h_dim)
        time_intervals = torch.cat([
            t_start.reshape(N, 1),
            t_end.reshape(N, 1)
        ], dim=1)

        yt = self.ode_solver(y0, time_intervals)
        hidden_out = yt.squeeze(1)
        output_features = self.hidden_to_output(hidden_out)
        zt = output_features.reshape(B, C, self.input_dim)

        # Loss terms.
        if target is None:
            target = features  # Default to autoencoding reconstruction.
        mse_loss = F.mse_loss(zt, target)
        kl_loss = self.kl_solver(w1, m1, v1, w2, m2, v2) if mode == 'train' else torch.tensor(0.0, device=device)
        var_reg = v1.mean() + v2.mean()
        total_loss = mse_loss + kl_weight * kl_loss + var_weight * var_reg + kl2_weight * kl2_loss

        return zt, total_loss, w2, m2, v2, derivative2
