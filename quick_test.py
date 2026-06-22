#!/usr/bin/env python3
"""Quick test for CD simulator (reduced config for speed)."""
import sys
sys.path.insert(0, r'C:\Users\FMAYF\OneDrive - Instituto Politecnico Nacional\Documents\cd_ieee_package')
import cd_simulator as cd
import numpy as np

print('Quick test - Single trial ROC...')
env = cd.SpectrumEnvironment(seed=42)
trial = cd.run_all_methods(env, n_train=100, n_test_normal=100, n_test_covert=80, covert_power_db=-85)
for m in cd.METHODS:
    print(f'  {m:<15} AUC={trial[m]["auc"]:.4f}')

cd.plot_roc_curves(trial, 'ROC Curves (Covert Power = -85 dBm)')

print('Feature importance...')
X, y, _, _ = env.generate_dataset(100, 100, -85)
cd.plot_feature_importance(X, y)

print('Mini MC (5 trials)...')
mc = cd.monte_carlo_evaluation(n_trials=5, n_train=100, n_test_normal=100, n_test_covert=80, covert_power_db=-85)
cd.plot_auc_comparison(mc)
print('Done quick test.')
