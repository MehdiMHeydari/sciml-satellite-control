| scenario | controller | final error (m) | int error dt (m*s) | fuel (g) | time to 10 m (s) | success |
|---|---|---|---|---|---|---|
| 500 m radial (harness) | PD (Drew) | 0.00 | 50066 | 9.24 | 295 | 1.00 |
| 500 m radial (harness) | CWH-LQR (slow) | 2.07 | 334163 | 2.04 | 2193 | 1.00 |
| 500 m radial (harness) | Koopman-LQR (slow) | 2.07 | 334172 | 2.04 | 2193 | 1.00 |
| 500 m radial (harness) | CWH-LQR (fast) | 0.01 | 148070 | 3.87 | 1128 | 1.00 |
| 500 m radial (harness) | Koopman-LQR (fast) | 0.01 | 148072 | 3.87 | 1128 | 1.00 |
| 500 m radial (harness) | PPO (3 seeds) | 14.85 | 352242 | 2.52 | 2284 | 0.33 |
| 2 km radial + 2 km along-track | PD (Drew) | 0.00 | 293937 | 52.18 | 405 | 1.00 |
| 2 km radial + 2 km along-track | CWH-LQR (slow) | 8.20 | 1798162 | 8.56 | 2917 | 1.00 |
| 2 km radial + 2 km along-track | Koopman-LQR (slow) | 8.20 | 1798211 | 8.56 | 2917 | 1.00 |
| 2 km radial + 2 km along-track | CWH-LQR (fast) | 0.08 | 849418 | 21.89 | 1627 | 1.00 |
| 2 km radial + 2 km along-track | Koopman-LQR (fast) | 0.08 | 849511 | 21.89 | 1627 | 1.00 |
| 2 km radial + 2 km along-track | PPO (3 seeds) | 42.90 | 2127169 | 9.55 | n/a | 0.00 |
