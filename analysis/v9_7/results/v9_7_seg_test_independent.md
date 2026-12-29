# v9.7 — held-out segmentation performance on participant-independent test scans

Test scans: 44 (12 OAI, 32 hospital). Participant also in training or validation: 6 (3 OAI, 3 hospital). Independent: 38 (9 OAI, 29 hospital).

Values mean (SD); per-scan metrics as in the original evaluation.

| Structure | Dice, all | Dice, OAI | Dice, hospital | HD95 mm, all | ASSD mm, all | Dice, all 44 scans | Dice, the excluded scans |
|---|--:|--:|--:|--:|--:|--:|--:|
| Patella (bone) | 0.958 (0.029) | 0.929 (0.018) | 0.967 (0.026) | 1.05 (1.00) | 0.27 (0.34) | 0.957 (0.028) | 0.952 (0.021) |
| Femur (bone) | 0.981 (0.010) | 0.969 (0.005) | 0.985 (0.008) | 1.73 (4.05) | 0.25 (0.41) | 0.981 (0.010) | 0.977 (0.013) |
| Tibia (bone) | 0.965 (0.068) | 0.915 (0.132) | 0.981 (0.009) | 2.36 (4.94) | 0.50 (1.15) | 0.966 (0.063) | 0.973 (0.014) |
| Patellar cartilage | 0.871 (0.085) | 0.763 (0.073) | 0.905 (0.055) | 1.05 (1.18) | 0.24 (0.25) | 0.865 (0.085) | 0.826 (0.083) |
| Femoral cartilage | 0.868 (0.055) | 0.800 (0.034) | 0.890 (0.041) | 0.66 (0.54) | 0.18 (0.14) | 0.864 (0.057) | 0.832 (0.062) |
| Tibial cartilage | 0.829 (0.085) | 0.733 (0.053) | 0.858 (0.070) | 1.08 (0.82) | 0.28 (0.26) | 0.828 (0.082) | 0.824 (0.069) |
| Medial meniscus | 0.907 (0.050) | 0.848 (0.032) | 0.925 (0.039) | 0.90 (0.78) | 0.18 (0.12) | 0.907 (0.048) | 0.905 (0.041) |
| Lateral meniscus | 0.909 (0.047) | 0.845 (0.031) | 0.928 (0.031) | 0.92 (0.84) | 0.17 (0.13) | 0.905 (0.048) | 0.883 (0.053) |
| Anterior cruciate ligament | 0.799 (0.098) | 0.788 (0.074) | 0.803 (0.105) | 2.09 (1.33) | 0.38 (0.36) | 0.795 (0.100) | 0.767 (0.115) |
| Posterior cruciate ligament | 0.859 (0.092) | 0.812 (0.035) | 0.873 (0.099) | 1.66 (1.66) | 0.33 (0.33) | 0.858 (0.087) | 0.854 (0.054) |
| Patellar tendon | 0.872 (0.160) | 0.709 (0.271) | 0.922 (0.040) | 1.21 (1.48) | 0.30 (0.36) | 0.871 (0.150) | 0.865 (0.075) |

Macro-average Dice across 11 structures: 0.893 ± 0.051 (OAI 0.828; hospital 0.913).
