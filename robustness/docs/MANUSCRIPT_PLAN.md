# Manuscript plan

## Proposed title

**Mechanical Work and Robustness in Simulated Humanoid Locomotion: A Multi-Scenario Evaluation of PPO and SAC**

## Central question

Under a matched environment-interaction budget and controlled neural-network widths, how do PPO and SAC compare in nominal locomotion, mechanical-work requirements, and out-of-condition robustness?

## Planned article structure

1. Introduction: humanoid locomotion as continuous, contact-rich control; why reward alone is insufficient; research question and contributions.
2. Related work: model-based humanoid control; MuJoCo and standardized RL benchmarks; PPO and SAC; reproducibility and multi-seed evaluation; mechanical-work and cost-of-transport metrics; robustness under dynamics and observation perturbations.
3. Mathematical formulation: multibody dynamics, MDP, PPO objective, SAC objective, mechanical power/work, cost of transport, and survival probability.
4. Experimental methodology: environment, policy architectures, hyperparameters, seeds, interaction budget, hardware/software, evaluation seeds, perturbation scenarios, metrics, and statistical analysis.
5. Results: learning curves; nominal policy distributions; scenario-wise robustness; mechanical-work trade-offs; compute cost; paired seed-level comparisons.
6. Discussion: algorithmic trade-offs, robustness failure modes, energy-performance interpretation, and limits of simulation.
7. Limitations and threats to validity: simulator fidelity, perturbation magnitudes, fixed policy architecture widths, finite seed count, mechanical rather than electrical energy, and no hardware transfer claim.
8. Conclusion.

## Planned figures

- Figure 1: benchmark workflow and paired experimental design.
- Figure 2: nominal learning curves with across-seed confidence intervals.
- Figure 3: nominal return, speed, and cost-of-transport distributions across training seeds.
- Figure 4: scenario-wise survival-rate heatmap.
- Figure 5: speed versus cost-of-transport trade-off.
- Figure 6: robustness degradation relative to nominal performance across perturbation levels.
- Figure 7: training wall-clock time across independent runs.

## Planned tables

- Table 1: PPO/SAC hyperparameters, initialization, and controlled network settings.
- Table 2: perturbation scenarios and parameter values.
- Table 3: seed-level nominal and perturbed outcomes with confidence intervals.
- Table 4: paired SAC-minus-PPO differences, effect sizes, exact permutation p-values, and Holm-adjusted values.
- Table 5: hardware and software environment.

No numerical result is to be written into the manuscript until the complete experiment has run and the analysis output has been checked. The final submission file must comply with the journal's current Word and multilingual front-matter requirements.
