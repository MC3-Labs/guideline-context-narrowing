# Item 1.5 — exact penalty-denominator correction

Rescored 5440 primary-grid grades with `amega_penalty_v1`; 120 totals changed (all in the three penalty questions), max |Δ| per question-score = 0.1965.
Records the rescorer refused (incomplete item set, copied unchanged): 1 — amega-14__amega-14-q4__relevant__gemini-3.1-pro-preview__bge-m3__k3__by_gemini-3.5-flash.grade.json (penalty question: False)

Per affected question (all models × conditions):
             count    mean     min     max
question_id                               
amega-10-q5     40 -0.1189 -0.1965 -0.0351
amega-8-q4      40 -0.0608 -0.1084 -0.0176
amega-8-q5      40 -0.0607 -0.0944 -0.0167

35 contrasts: max |Δ effect| = 0.00113 (draft's derived bound ±0.00420); sign changes: 0; CI-below-zero flags changed: 0.
Arm means: max |Δ| = 0.00270.

Corrected 35-cell grid (effect [95% case-cluster CI]):
condition                               rel k=3                  rel k=5                 rel k=10                irrel k=3                irrel k=5               irrel k=10              full_source
model                                                                                                                                                                                                
claude-opus-5           -0.016 [-0.029, -0.003]  -0.022 [-0.033, -0.010]  -0.017 [-0.038, +0.003]  -0.022 [-0.037, -0.007]  -0.017 [-0.032, -0.004]  -0.016 [-0.035, +0.003]  -0.037 [-0.058, -0.016]
claude-haiku-4-5        -0.088 [-0.123, -0.054]  -0.119 [-0.153, -0.088]  -0.121 [-0.161, -0.084]  -0.118 [-0.157, -0.082]  -0.124 [-0.168, -0.077]  -0.123 [-0.175, -0.074]  -0.030 [-0.056, -0.005]
gemini-3.5-flash        -0.086 [-0.110, -0.062]  -0.112 [-0.141, -0.083]  -0.129 [-0.153, -0.103]  -0.075 [-0.113, -0.040]  -0.076 [-0.113, -0.038]  -0.100 [-0.146, -0.052]  -0.086 [-0.129, -0.049]
gemini-3.1-pro-preview  -0.052 [-0.076, -0.026]  -0.131 [-0.163, -0.096]  -0.151 [-0.188, -0.116]  -0.045 [-0.073, -0.015]  -0.095 [-0.142, -0.047]  -0.100 [-0.143, -0.054]  -0.094 [-0.132, -0.054]
gemini-3.5-flash-lite   -0.095 [-0.118, -0.072]  -0.106 [-0.144, -0.071]  -0.117 [-0.141, -0.090]  -0.105 [-0.145, -0.067]  -0.093 [-0.136, -0.052]  -0.103 [-0.153, -0.055]  -0.081 [-0.117, -0.044]
