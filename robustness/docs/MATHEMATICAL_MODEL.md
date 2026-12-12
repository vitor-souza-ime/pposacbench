# Mathematical model and algorithmic formulation

## Humanoid dynamics

The simulated humanoid is represented as a constrained multibody system. Its generalized coordinates and velocities are denoted by `q` and `q_dot`. The continuous-time dynamics can be written as

\[
M(q)\ddot q + C(q,\dot q)\dot q + g(q)
= B(q)\tau + J(q)^T\lambda,
\]

where `M` is the generalized inertia matrix, `C` contains Coriolis and centrifugal terms, `g` is gravity, `B` maps actuator inputs to generalized forces, `J` is the contact Jacobian, and `lambda` contains contact forces. MuJoCo numerically integrates the equations and contact constraints.

## Markov decision process

The control task is formulated as an MDP

\[
\mathcal M=(\mathcal S,\mathcal A,P,r,\gamma),
\]

where the observation contains the humanoid configuration and velocity variables supplied by Humanoid-v4, the action is a bounded continuous actuator command, `P` is the simulator transition kernel, `r` is the environment reward, and `gamma` is the discount factor. The policy is trained in nominal dynamics and evaluated in perturbed dynamics.

## PPO objective

PPO optimizes a clipped surrogate objective. For the probability ratio

\[
\rho_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{old}}(a_t\mid s_t)},
\]

the policy objective is

\[
L^{CLIP}(\theta)=\mathbb E_t\left[\min\left(\rho_t(\theta)\hat A_t,
\operatorname{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon)\hat A_t\right)\right],
\]

where `A_hat` is the generalized-advantage estimate and `epsilon` is the clipping parameter. The implementation additionally optimizes a value-function loss and uses the configured entropy and gradient-norm terms.

## SAC objective

SAC learns two action-value critics and a stochastic actor. The target value is

\[
y_t=r_t+\gamma(1-d_t)\left[\min_{i\in\{1,2\}}Q_{\bar\phi_i}(s_{t+1},a_{t+1})
-\alpha\log\pi_\theta(a_{t+1}\mid s_{t+1})\right],
\]

with `a_(t+1)` sampled from the current policy. The actor objective is

\[
J_\pi(\theta)=\mathbb E_{s\sim\mathcal D, a\sim\pi_\theta}
\left[\alpha\log\pi_\theta(a\mid s)-\min_i Q_{\phi_i}(s,a)\right],
\]

where `D` is the replay buffer and `alpha` is the entropy temperature, automatically adjusted in the configured implementation.

## Mechanical work and cost of transport

At each MuJoCo physics substep, generalized actuator power is computed as

\[
P_{act}(t)=\tau_{act}(t)^T\dot q(t)
=\texttt{qfrc\_actuator}^T\texttt{qvel}.
\]

Positive and negative mechanical work are integrated separately:

\[
W^+=\sum_{k=1}^{N}\max(P_{act,k},0)\Delta t,\qquad
W^-=\sum_{k=1}^{N}\max(-P_{act,k},0)\Delta t.
\]

The absolute-work measure is \(W_{abs}=W^++W^-\). The cost of transport is

\[
CoT=\frac{W^+}{m g d_h},
\]

where `m` is the total humanoid body mass, `g` is gravitational acceleration, and `d_h` is the accumulated horizontal path length. CoT is undefined when horizontal path length is zero. The measure represents simulated actuator mechanical work and must not be interpreted as electrical energy consumption.

## Robustness outcome

For a test scenario `c`, the empirical survival probability is

\[
\hat p_{survive}(c)=\frac{1}{N}\sum_{i=1}^{N}
\mathbb I[\text{episode }i\text{ reaches the time limit without termination}].
\]

Scenario-specific outcomes are reported separately rather than hidden inside an arbitrary weighted robustness score.
