---
{
  "id": "robotics-state-estimation-control",
  "title": "Robotics: state estimation, Kalman filtering, PID control, and safety limits",
  "domain": "robotics",
  "subdomain": "Estimation and feedback control",
  "tags": [
    "robotics",
    "kalman-filter",
    "pid-control",
    "state-estimation",
    "anti-windup"
  ],
  "aliases": [
    "linear Kalman predict-update",
    "PID anti-windup clamping",
    "EKF UKF SLAM overview"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "stats-probability",
    "linear algebra and state-space models",
    "basic calculus and discrete-time dynamics"
  ],
  "related_entries": [
    "ts-advanced-probabilistic",
    "or-linear-integer-routing",
    "rl-mdp-bellman",
    "edge-computing-federated-iot"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "numpy": [
      "2.5.1"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "A New Approach to Linear Filtering and Prediction Problems",
      "url": "https://ntrs.nasa.gov/citations/19600008341",
      "version": "ASME J. Basic Eng. 82(D):35-45, 1960 (NASA NTRS 19600008341)",
      "accessed_at": "2026-12-22",
      "kind": "peer-reviewed-research",
      "claims": [
        "Establishes the recursive minimum-mean-square-error linear state estimator (Kalman filter) using state transition prediction and innovation-based measurement updates."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "Kalman Filtering — SciPy Cookbook",
      "url": "https://scipy-cookbook.readthedocs.io/items/KalmanFiltering.html",
      "version": "ReadTheDocs snapshot (accessed 2026-12-22)",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Illustrates discrete-time predict-update matrix recursion and process/measurement noise covariance tuning."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 with NumPy 2.5.1; deterministic 2D constant-velocity Kalman filter and clamped PID simulation."
  ],
  "verification_notes": "Both Kalman filter references verified HTTP 200 on 2026-12-22. 2D constant-velocity Kalman filter RMSE reduction and PID step-response with actuator saturation anti-windup verified on CPU.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Robotics: state estimation, Kalman filtering, PID control, and safety limits

## Summary

Robotic autonomy couples coordinate-frame kinematics with recursive state estimation (Kalman, EKF, UKF, and SLAM concepts) and closed-loop feedback control (PID with anti-windup and actuator limits) while guarding against sim-to-real transfer gaps and enforcing physical safety envelopes.

## Definition

A robot's **coordinate frames** (e.g., world, base, sensor/camera, end-effector) are linked by rigid-body homogeneous transforms $T \in SE(3)$ composed of rotation $R \in SO(3)$ and translation $t \in \mathbb{R}^3$. **Forward kinematics** computes end-effector pose from joint angles; **inverse kinematics** solves for joint commands achieving a desired pose. **State estimation** fuses noisy motion models and sensor measurements to recover latent state $x_k$ (position, velocity, orientation), and **feedback control** computes bounded actuator command $u_k$ driving tracking error $e_k = r_k - \hat{x}_k$ to zero.

## Mathematical foundations

- **Discrete-time linear Kalman filter**: For linear dynamics $x_k = F x_{k-1} + B u_{k-1} + w_k$ ($w_k \sim \mathcal{N}(0, Q)$) and observation $z_k = H x_k + v_k$ ($v_k \sim \mathcal{N}(0, R)$):
  - **Predict**:
    $$\hat{x}_{k|k-1} = F \hat{x}_{k-1|k-1} + B u_{k-1}, \qquad P_{k|k-1} = F P_{k-1|k-1} F^\top + Q$$
  - **Update**: Let innovation $y_k = z_k - H \hat{x}_{k|k-1}$ and innovation covariance $S_k = H P_{k|k-1} H^\top + R$. The **Kalman gain** is $K_k = P_{k|k-1} H^\top S_k^{-1}$:
    $$\hat{x}_{k|k} = \hat{x}_{k|k-1} + K_k y_k, \qquad P_{k|k} = (I - K_k H) P_{k|k-1}$$
  - For numerical symmetry/positive-definiteness, production code uses the **Joseph form**: $P_{k|k} = (I - K_k H) P_{k|k-1} (I - K_k H)^\top + K_k R K_k^\top$.

- **Nonlinear extensions (conceptual)**: **EKF** linearizes nonlinear $f(x, u), h(x)$ via Jacobians; **UKF** propagates deterministic sigma points through nonlinear functions without derivatives (better second-order accuracy). **SLAM** jointly estimates robot trajectory and an environmental landmark map while closing loops to cancel accumulated odometry drift.

- **Discrete PID controller with anti-windup**: Given error $e_k = r_k - \hat{y}_k$ and sample interval $\Delta t$:

  $$u_{\mathrm{raw},k} = K_p e_k + K_i I_k + K_d \frac{e_k - e_{k-1}}{\Delta t}, \qquad u_k = \operatorname{clip}(u_{\mathrm{raw},k}, u_{\min}, u_{\max})$$

  When $u_{\mathrm{raw},k}$ saturates, **conditional-integration anti-windup** pauses integrating $I_k \leftarrow I_k + e_k \Delta t$ whenever the error pushes further into saturation, preventing huge overshoot after the setpoint is crossed.

## Mechanism

The Kalman gain $K_k$ dynamically weights model prediction versus noisy measurements: when measurement noise $R$ is small relative to state uncertainty $P_{k|k-1}$, $K_k$ trusts the sensor; when $R$ is large, $K_k$ relies on smooth kinematics. In closed-loop deployment, **sim-to-real transfer** suffers from unmodeled friction, latency, sensor bias, and payload shifts; domain randomization in simulation, system identification, and hardware-in-the-loop (HIL) validation bridge the gap. Hard **safety limits** (position/velocity bounds, watchdog timeouts, emergency-stop interlocks) always wrap learned or PID controllers outside the inner loop.

## When to use

- Real-time low-latency state smoothing and sensor fusion (IMU, wheel odometry, GPS, LiDAR) at deterministic loop rates (10-1,000 Hz).
- Single-axis or decoupled servo/velocity/thermal tracking where well-tuned PID with anti-windup meets settling-time and overshoot specifications.

## When not to use

- Strongly multimodal beliefs (e.g., global kidnapped-robot localization), where single-Gaussian Kalman/EKF filters collapse (use particle filters instead).
- Highly coupled multi-variable dynamics with strict state constraints inside the controller (prefer Model Predictive Control, MPC).
- Unvalidated learned policies commanding physical actuators directly without torque/velocity saturation and independent safety monitors.

## Implementation

The script simulates (1) a 2D constant-velocity object observed with noisy position sensors, applying a linear Kalman filter with Joseph-form covariance update and confirming significant RMSE reduction over raw measurements; (2) a first-order plant controlled by a saturated PID loop with conditional-integration anti-windup, comparing overshoot against naive unbounded integration.

```python
import numpy as np


def run_kalman_cv(z_meas: np.ndarray, dt: float = 0.1, q_scale: float = 0.05, r_std: float = 0.8) -> np.ndarray:
    # State: [x, y, vx, vy]
    f = np.array([
        [1.0, 0.0, dt, 0.0],
        [0.0, 1.0, 0.0, dt],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    h = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ])
    q = q_scale * np.eye(4)
    r = (r_std ** 2) * np.eye(2)
    x = np.array([z_meas[0, 0], z_meas[0, 1], 0.0, 0.0])
    p = np.eye(4) * 2.0
    eye = np.eye(4)
    est = np.zeros((len(z_meas), 4))
    for k, z in enumerate(z_meas):
        # Predict
        x_pred = f @ x
        p_pred = f @ p @ f.T + q
        # Update (Joseph form)
        y = z - h @ x_pred
        s = h @ p_pred @ h.T + r
        k_gain = p_pred @ h.T @ np.linalg.inv(s)
        x = x_pred + k_gain @ y
        ikh = eye - k_gain @ h
        p = ikh @ p_pred @ ikh.T + k_gain @ r @ k_gain.T
        est[k] = x
    return est


def sim_pid(setpoint: float = 10.0, steps: int = 120, dt: float = 0.1, anti_windup: bool = True) -> tuple[float, float]:
    kp, ki, kd = 1.8, 1.2, 0.15
    u_min, u_max = -4.0, 4.0
    y = 0.0
    integ = 0.0
    prev_e = setpoint - y
    peak = y
    for _ in range(steps):
        e = setpoint - y
        deriv = (e - prev_e) / dt
        u_raw = kp * e + ki * integ + kd * deriv
        u = float(np.clip(u_raw, u_min, u_max))
        # Conditional integration anti-windup
        saturated_same_dir = (u != u_raw) and (np.sign(e) == np.sign(u_raw))
        if not anti_windup or not saturated_same_dir:
            integ += e * dt
        # First-order damped plant: dy/dt = -0.3*y + u
        y += dt * (-0.3 * y + u)
        peak = max(peak, y)
        prev_e = e
    overshoot = max(0.0, peak - setpoint)
    return y, overshoot


rng = np.random.default_rng(42)
t_steps = 80
dt = 0.1
true_pos = np.column_stack([0.8 * np.arange(t_steps) * dt, 0.5 * np.arange(t_steps) * dt])
noisy_pos = true_pos + rng.normal(scale=0.8, size=true_pos.shape)
est = run_kalman_cv(noisy_pos, dt=dt)

rmse_raw = float(np.sqrt(np.mean((noisy_pos - true_pos) ** 2)))
rmse_kf = float(np.sqrt(np.mean((est[:, :2] - true_pos) ** 2)))
assert rmse_kf < rmse_raw * 0.6

y_aw, os_aw = sim_pid(anti_windup=True)
y_no, os_no = sim_pid(anti_windup=False)
assert abs(y_aw - 10.0) < 0.2
assert os_aw < os_no

print(
    f"KF_rmse={rmse_kf:.3f} vs raw={rmse_raw:.3f}, "
    f"PID_aw_final={y_aw:.2f} (overshoot={os_aw:.2f} vs naive={os_no:.2f})"
)
```

## Best practices

- Verify coordinate-frame conventions (right-handed vs left-handed, radians vs degrees, timestamp alignment) using static transformation tests before field runs.
- Use the Joseph-form covariance update so floating-point round-off never produces non-positive-definite $P_{k|k}$.
- Check the **Normalized Innovation Squared (NIS)** $y_k^\top S_k^{-1} y_k$ against $\chi^2_m$ ($m$ = measurement dimension) to validate $Q$ and $R$ tuning and reject sensor outliers.
- Always pair actuator commands with rate limiters, saturation clamps, watchdog timers, and anti-windup protection.

## Common mistakes

- **Skipping anti-windup on saturated actuators**: Integral error accumulates during slewing or stalled loads, causing severe overshoot and potential mechanical damage.
- **Unfiltered derivative kick on setpoint steps**: Differentiating raw $e_k$ instead of measured output $-\dot{y}_k$ creates violent actuator spikes when targets jump.
- **Ignoring sensor timestamp jitter / clock skew**: Fusing delayed camera frames as if current introduces systematic lag oscillations.
- **Assuming simulation parameters match real hardware**: Failing to account for backlash, wheel slip, battery voltage sag, and communication delay breaks sim-to-real transfer.

## Evaluation and validation

- Test estimators with both synthetic RMSE/NIS consistency checks and real recorded bag/log replays covering dropout and spike faults.
- Evaluate controllers on step-response metrics: rise time, settling time, percent overshoot, steady-state error, and disturbance rejection.
- Enforce staged verification: simulation -> hardware-in-the-loop -> tethered/speed-limited field trial -> full operation.

## Computational considerations

- For small state dimension $d \le 12$, Kalman filter predict/update takes microseconds on CPU ($O(d^3)$).
- Keep control loops deterministic (fixed $\Delta t$, zero dynamic allocations inside inner loops) and separate heavy perception/planning onto asynchronous threads with timestamped queues.

## References

- [A New Approach to Linear Filtering and Prediction Problems (Kalman, 1960)](https://ntrs.nasa.gov/citations/19600008341) — NASA NTRS 19600008341; accessed 2026-12-22.
- [Kalman Filtering — SciPy Cookbook](https://scipy-cookbook.readthedocs.io/items/KalmanFiltering.html) — snapshot; accessed 2026-12-22.

## Related entries

- `ts-advanced-probabilistic`
- `or-linear-integer-routing`
- `rl-mdp-bellman`
- `edge-computing-federated-iot`
