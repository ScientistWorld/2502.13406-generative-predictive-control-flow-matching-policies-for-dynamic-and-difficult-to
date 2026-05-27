# Method

The paper proposes Generative Predictive Control (GPC). The method alternates between sampling-based predictive control and supervised conditional flow matching.

For each simulated state, predictive-sampling SPC draws Gaussian action-sequence candidates around the previous horizon, rolls each sequence through the dynamics, and keeps the lowest-cost candidate. These improved action sequences are stored as training targets.

The policy is a conditional flow model. Given a noised action sequence, observation, and flow time `t`, it predicts the vector field from Gaussian noise toward the SPC target action sequence. Training uses the paper's flow-matching loss with cosine-distance weighting between the SPC update direction and the flow target direction.

At deployment, direct GPC integrates the learned vector field to generate the next action sequence. Warm-starting initializes the flow from the previous action sequence instead of pure Gaussian noise, preserving temporal consistency. GPC+ uses flow-generated candidates together with Gaussian candidates inside predictive sampling at inference time.

This reproduction implements the pendulum MLP setting from the paper: observation size 3, 0.5 second horizon, 5 planning knots, 50 Hz control, and a 1,541-parameter MLP flow network.
