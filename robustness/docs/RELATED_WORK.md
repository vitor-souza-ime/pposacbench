# Related-work map for the manuscript

This map organizes the literature that should be discussed in the article. The final manuscript should critically compare the scope and experimental evidence of each line of work rather than merely listing citations.

## Deep reinforcement learning for continuous control

PPO is an on-policy actor–critic method that constrains policy updates through a clipped surrogate objective (Schulman et al., 2017). SAC is an off-policy maximum-entropy actor–critic algorithm that combines replay-buffer reuse, twin critics, and stochastic policy optimization (Haarnoja et al., 2018). Their differences motivate evaluating both task performance and computational cost under a controlled interaction budget. Engstrom et al. (2020) show that implementation choices can materially affect measured PPO performance, reinforcing the need to disclose architecture, initialization, and optimizer settings. Stable-Baselines3 provides the standardized algorithm implementations used in this benchmark (Raffin et al., 2021).

## Humanoid and bipedal locomotion

Radosavovic et al. (2024) demonstrate learning-based humanoid locomotion in the real world using large-scale model-free RL and randomized simulation environments. Li et al. (2024/2025) study versatile, dynamic, and robust bipedal locomotion, including task and dynamics randomization and deployment on the Cassie platform. These studies establish that robustness and adaptability require evaluation beyond a single nominal walking condition.

Zhao et al. (2024) combine model-based gait generation and reinforcement learning for humanoid locomotion, including terrain and disturbance tests. Their hybrid control strategy differs from the direct policy comparison in this benchmark but motivates the use of controlled perturbation scenarios.

## Robustness and sim-to-real uncertainty

Campanaro et al. (2024) investigate random force injection as a mechanism for obtaining robust locomotion policies with limited dynamics randomization. Kim et al. (2025) systematically analyze sim-to-real transfer techniques for humanoid bipedal locomotion, including dynamics randomization, observation history, noise, delay, and perturbations. These studies motivate separating nominal training from out-of-condition evaluation and reporting each perturbation family explicitly.

The present protocol evaluates zero-shot robustness of nominally trained PPO and SAC policies under parameter and observation shifts. It does not claim sim-to-real transfer, and the tested perturbation magnitudes are simulator stress conditions rather than validated physical uncertainty bounds.

## Mechanical work and locomotion efficiency

Cost of transport is widely used to normalize locomotion energy by body weight and distance. Seok et al. (2015) discuss energy-loss mechanisms and report electrical and mechanical energy measures for the MIT Cheetah platform. Huang et al. (2026) introduce energy-constrained reinforcement learning for humanoid walking and evaluate sim-to-sim and sim-to-real behavior. This work is particularly relevant: the present study does not propose an energy-constrained controller. Instead, it compares the mechanical-work profiles of two standard RL algorithms as an evaluation dimension.

The MuJoCo actuator-work estimate used here is derived from generalized actuator forces and generalized velocities. It quantifies simulated mechanical work, not battery-level electrical consumption. This distinction must be stated wherever energy-related outcomes are discussed.

## Statistical reliability and reproducibility

Henderson et al. (2018) document sensitivity of deep RL conclusions to implementation and evaluation choices. Agarwal et al. (2021) analyze statistical uncertainty in the few-run regime and recommend uncertainty-aware reporting. These works motivate independent training seeds, paired comparisons, seed-level aggregation, bootstrap intervals, and explicit disclosure of the limited precision associated with ten runs.

## References to verify and format in the manuscript

- AGARWAL, R. et al. Deep reinforcement learning at the edge of the statistical precipice. *Advances in Neural Information Processing Systems*, v. 34, 2021.
- CAMPANARO, L.; GANGURAPWALA, S.; MERKT, W.; HAVOUTIS, I. Learning and deploying robust locomotion policies with minimal dynamics randomization. *Proceedings of Machine Learning Research*, v. 242, p. 578–590, 2024.
- ENGSTROM, L. et al. Implementation matters in deep RL: a case study on PPO and TRPO. In: *International Conference on Learning Representations*, 2020.
- HAARNOJA, T. et al. Soft actor-critic: off-policy maximum entropy deep reinforcement learning with a stochastic actor. *Proceedings of the 35th International Conference on Machine Learning*, p. 1861–1870, 2018.
- HENDERSON, P. et al. Deep reinforcement learning that matters. *Proceedings of the AAAI Conference on Artificial Intelligence*, v. 32, n. 1, 2018. DOI: 10.1609/aaai.v32i1.11694.
- HUANG, W. et al. ECO: energy-constrained optimization with reinforcement learning for humanoid walking. *IEEE Transactions on Automation Science and Engineering*, v. 23, p. 4861–4876, 2026. DOI: 10.1109/TASE.2026.3662755.
- KIM, D. et al. Bridging the reality gap: analyzing sim-to-real transfer techniques for reinforcement learning in humanoid bipedal locomotion. *IEEE Robotics & Automation Magazine*, v. 32, n. 1, p. 49–58, 2025. DOI: 10.1109/MRA.2024.3505784.
- LI, Z. et al. Reinforcement learning for versatile, dynamic, and robust bipedal locomotion control. *The International Journal of Robotics Research*, v. 44, n. 5, 2025. DOI: 10.1177/02783649241285161.
- RADOSAVOVIC, I. et al. Real-world humanoid locomotion with reinforcement learning. *Science Robotics*, v. 9, n. 89, eadi9579, 2024. DOI: 10.1126/scirobotics.adi9579.
- RAFFIN, A. et al. Stable-Baselines3: reliable reinforcement learning implementations. *Journal of Machine Learning Research*, v. 22, n. 268, p. 1–8, 2021.
- SCHULMAN, J. et al. Proximal policy optimization algorithms. arXiv:1707.06347, 2017.
- TODOROV, E.; EREZ, T.; TASSA, Y. MuJoCo: a physics engine for model-based control. In: *IEEE/RSJ International Conference on Intelligent Robots and Systems*, 2012. p. 5026–5033. DOI: 10.1109/IROS.2012.6386109.
- TOWERS, M. et al. Gymnasium: a standard interface for reinforcement learning environments. arXiv:2407.17032, 2024.
- SEOK, S. et al. Design principles for energy-efficient legged locomotion and implementation on the MIT Cheetah robot. *IEEE/ASME Transactions on Mechatronics*, v. 20, n. 3, p. 1117–1129, 2015. DOI: 10.1109/TMECH.2014.2339013.
- ZHAO, Z. et al. Fusing dynamics and reinforcement learning for control strategy: achieving precise gait and high robustness in humanoid robot locomotion. In: *IEEE-RAS International Conference on Humanoid Robots*, 2024. DOI: 10.1109/Humanoids58906.2024.10769920.
