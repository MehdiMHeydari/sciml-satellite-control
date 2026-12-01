| scenario | controller | final error (m) | int error dt (m*s) | fuel (g) | time to 10 m (s) | success |
|---|---|---|---|---|---|---|
| 500 m radial (harness) | PD (Drew) | 0.00 | 50066 | 9.24 | 295 | 1.00 |
| 500 m radial (harness) | CWH-LQR (slow) | 13.17 | 405320 | 2.51 | n/a | 0.00 |
| 500 m radial (harness) | Koopman-LQR (slow) | 13.16 | 405272 | 2.51 | n/a | 0.00 |
| 500 m radial (harness) | CWH-LQR (fast) | 0.01 | 147492 | 3.61 | 1123 | 1.00 |
| 500 m radial (harness) | Koopman-LQR (fast) | 0.01 | 147492 | 3.61 | 1123 | 1.00 |
| 500 m radial (harness) | PPO (3 seeds) | 18.55 | 356144 | 1.78 | n/a | 0.00 |
| 2 km radial + 2 km along-track | PD (Drew) | 0.00 | 293937 | 52.18 | 405 | 1.00 |
| 2 km radial + 2 km along-track | CWH-LQR (slow) | 77.47 | 2319543 | 13.09 | n/a | 0.00 |
| 2 km radial + 2 km along-track | Koopman-LQR (slow) | 77.42 | 2319226 | 13.09 | n/a | 0.00 |
| 2 km radial + 2 km along-track | CWH-LQR (fast) | 0.08 | 844818 | 20.47 | 1620 | 1.00 |
| 2 km radial + 2 km along-track | Koopman-LQR (fast) | 0.08 | 844897 | 20.46 | 1620 | 1.00 |
| 2 km radial + 2 km along-track | PPO (3 seeds) | 39.05 | 1990226 | 7.93 | n/a | 0.00 |
