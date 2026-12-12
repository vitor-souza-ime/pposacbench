import pandas as pd
from pposacbench.statistics import summarize_final_evaluations, summarize_learning_curves, compute_learning_curve_auc
from pposacbench.plotting import plot_learning_curves, plot_final_seed_distributions, plot_learning_auc


def test_core_plots_are_created(tmp_path):
    rows=[]
    for alg, off in [("PPO", 0), ("SAC", 3)]:
        for seed in [0,1,2]:
            for ep in range(2):
                for step in [50,100]:
                    rows.append({"algorithm":alg,"training_seed":seed,"episode_index":ep,
                      "checkpoint_timesteps":step,"episode_reward":off+seed+step/10+ep,
                      "max_forward_displacement_m":off/10+seed/10+step/100+ep/100,
                      "episode_length_steps":100+seed+step+ep,
                      "mean_abs_action":.2,"rms_action":.3,"mean_action_delta_rms":.1,
                      "terminated":ep==0,"truncated":ep==1})
    frame=pd.DataFrame(rows)
    per_seed, summary=summarize_final_evaluations(frame[frame.checkpoint_timesteps==100])
    curve=summarize_learning_curves(frame)
    auc=compute_learning_curve_auc(frame)
    per_seed.to_csv(tmp_path/'seed.csv',index=False); summary.to_csv(tmp_path/'summary.csv',index=False)
    curve.to_csv(tmp_path/'curve.csv',index=False); auc.to_csv(tmp_path/'auc.csv',index=False)
    assert len(plot_learning_curves(tmp_path/'curve.csv',tmp_path/'figs')) == 3
    assert len(plot_final_seed_distributions(tmp_path/'seed.csv',tmp_path/'summary.csv',tmp_path/'figs')) == 3
    plot_learning_auc(tmp_path/'auc.csv',tmp_path/'figs')
    assert len(list((tmp_path/'figs').glob('*.png'))) == 7
