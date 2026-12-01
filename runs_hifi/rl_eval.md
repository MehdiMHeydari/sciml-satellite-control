Plant: hifi, x=1 <-> 100 km, reference orbit 500 km / 51.6 deg, J2=True. PPO: mean +/- std over 3 seeds. Training data: 10240000 transitions, 566 s CPU wall time per seed.

| scenario | controller | accuracy int |x| dt | fuel int |u| dt | median final err | success rate | time to converge |
|---|---|---|---|---|---|---|
| train | ref LQR | 11.021 | 3.886 | 0.008 | 0.867 | 4.676 |
| train | PPO | 5.042 +/- 0.035 | 3.477 +/- 0.039 | 0.014 +/- 0.003 | 0.977 +/- 0.021 | 4.151 +/- 0.069 |
| ood | ref LQR | 146.338 | 12.215 | 8.152 | 0.311 | 6.080 |
| ood | PPO | 110.432 +/- 2.674 | 10.777 +/- 0.130 | 0.178 +/- 0.039 | 0.455 +/- 0.017 | 5.831 +/- 0.110 |
| ood_orbit_low | ref LQR | 11.022 | 3.887 | 0.008 | 0.867 | 4.676 |
| ood_orbit_low | PPO | 5.043 +/- 0.035 | 3.478 +/- 0.039 | 0.014 +/- 0.003 | 0.978 +/- 0.022 | 4.154 +/- 0.068 |
| ood_orbit_high | ref LQR | 11.030 | 3.884 | 0.008 | 0.867 | 4.675 |
| ood_orbit_high | PPO | 5.040 +/- 0.036 | 3.474 +/- 0.039 | 0.014 +/- 0.003 | 0.976 +/- 0.020 | 4.146 +/- 0.072 |
| orekit_validation | ref LQR | 18.343 | 5.725 | 0.010 | 0.688 | 4.773 |
| hifi_same_starts | ref LQR | 18.345 | 5.724 | 0.010 | 0.688 | 4.773 |
| orekit_validation | PPO | 9.096 +/- 0.050 | 4.522 +/- 0.045 | 0.014 +/- 0.003 | 0.917 +/- 0.078 | 4.640 +/- 0.146 |
| hifi_same_starts | PPO | 9.096 +/- 0.050 | 4.522 +/- 0.044 | 0.014 +/- 0.003 | 0.917 +/- 0.078 | 4.640 +/- 0.146 |

Monte Carlo stability region (success rate vs start-box half-width):

| controller | hw 0.5 | hw 1.0 | hw 1.5 | hw 2.0 | hw 2.5 | hw 3.0 |
|---|---|---|---|---|---|---|
| ref LQR | 1.00 | 0.85 | 0.62 | 0.46 | 0.32 | 0.27 |
| PPO | 1.00 | 0.99 | 0.82 | 0.66 | 0.47 | 0.42 |
