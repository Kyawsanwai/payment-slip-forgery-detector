# Thesis Benchmark Results — Chapter 4/5 Summary

All tables below summarize the leak-free Google Colab T4 GPU evaluation (`n=100` held-out multi-font KBZPay v2 receipts, seeds `9000..9099`, `easyocr`), generated with **0% real customer data**.

## 1. Visual Figures

- **Compression & Messaging App Degradation:** ![Compression Degradation](figures/fig1_compression_degradation.svg)
- **3-Model Architecture Ablation:** ![Model Ablation](figures/fig2_model_ablation.svg)
- **Qualitative Localization Under Telegram Q78:** ![Qualitative Localization](figures/fig3_qualitative_localization.png)

## 2. Full 3-Model Comparison Table (`n=100` Held-Out Slips)

| Compression Tier | Baseline 1 (AUC / Acc / FPR / F1) | Baseline 2 (AUC / Acc / FPR / F1) | Proposed Dual-Stream (AUC / Acc / FPR / F1) |
| :--- | :---: | :---: | :---: |
| Clean (Base) | `0.862` / `79%` / `22%` / `0.849` | `0.888` / `85%` / `16%` / `0.852` | **`0.968` / `94%` / `12%` / `0.857`** |
| JPEG Q90 | `0.851` / `78%` / `24%` / `0.849` | `0.889` / `82%` / `22%` / `0.855` | **`0.957` / `91%` / `16%` / `0.894`** |
| JPEG Q75 | `0.885` / `79%` / `28%` / `0.844` | `0.891` / `80%` / `28%` / `0.849` | **`0.955` / `90%` / `20%` / `0.889`** |
| JPEG Q50 | `0.857` / `74%` / `36%` / `0.846` | `0.895` / `82%` / `26%` / `0.846` | **`0.936` / `89%` / `20%` / `0.878`** |
| Viber (Q72) | `0.852` / `74%` / `34%` / `0.846` | `0.883` / `80%` / `26%` / `0.857` | **`0.933` / `86%` / `24%` / `0.853`** |
| Messenger (Q65) | `0.890` / `79%` / `32%` / `0.846` | `0.906` / `66%` / `62%` / `0.812` | **`0.954` / `77%` / `46%` / `0.802`** |
| Telegram (Q78) | `0.860` / `76%` / `32%` / `0.842` | `0.917` / `83%` / `22%` / `0.856` | **`0.950` / `90%` / `18%` / `0.864`** |

## 3. Copy-Paste LaTeX Table (`booktabs`)

```latex
\begin{table}[htbp]
  \centering
  \caption{Multi-compression evaluation across 100 held-out mobile payment receipts (Colab T4, EasyOCR).}
  \label{tab:compression_benchmark}
  \begin{tabular}{l ccc ccc ccc}
    \toprule
    & \multicolumn{3}{c}{Baseline 1 (ELA+Noise)} & \multicolumn{3}{c}{Baseline 2 (RGB U-Net)} & \multicolumn{3}{c}{Proposed Dual-Stream} \\
    \cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10}
    Tier & AUC & Acc & F1 & AUC & Acc & F1 & AUC & Acc & F1 \\
    \midrule
        Clean (Base) & 0.862 & 79\% & 0.849 & 0.888 & 85\% & 0.852 & \textbf{0.968} & \textbf{94\%} & \textbf{0.857} \\
        JPEG Q90 & 0.851 & 78\% & 0.849 & 0.889 & 82\% & 0.855 & \textbf{0.957} & \textbf{91\%} & \textbf{0.894} \\
        JPEG Q75 & 0.885 & 79\% & 0.844 & 0.891 & 80\% & 0.849 & \textbf{0.955} & \textbf{90\%} & \textbf{0.889} \\
        JPEG Q50 & 0.857 & 74\% & 0.846 & 0.895 & 82\% & 0.846 & \textbf{0.936} & \textbf{89\%} & \textbf{0.878} \\
        Viber (Q72) & 0.852 & 74\% & 0.846 & 0.883 & 80\% & 0.857 & \textbf{0.933} & \textbf{86\%} & \textbf{0.853} \\
        Messenger (Q65) & 0.890 & 79\% & 0.846 & 0.906 & 66\% & 0.812 & \textbf{0.954} & \textbf{77\%} & \textbf{0.802} \\
        Telegram (Q78) & 0.860 & 76\% & 0.842 & 0.917 & 83\% & 0.856 & \textbf{0.950} & \textbf{90\%} & \textbf{0.864} \\
    \bottomrule
  \end{tabular}
\end{table}
```

## 4. Calibrated Local Mobile-ROI Evaluation (`d87e7a2`, `n=40` Held-Out)

With mobile chrome masking (`y=0.10..0.66`) and top-2% ROI pooling (`0.90 * mask_score + 0.10 * img_prob`):
- **Clean / Q90 / Q75 / Telegram (Q78):** `1.0000` ROC-AUC, `90.0–92.5%` Accuracy, **`0.0%` FPR**, `0.856–0.893` Pixel F1.
- **JPEG Q50 / Viber (Q72):** `0.9800–0.9850` ROC-AUC, `87.5–90.0%` Accuracy, **`5.0%` FPR**, `0.861–0.882` Pixel F1.

## 5. Key Discussion Points for Chapter 5

1. **Multi-Domain Fusion Advantage:** Combining RGB structural cues with native-resolution ELA/SRM/DCT residuals via Cross-Stream Gated Attention outperforms ELA-only ResNet-18 (`+10.5%` Clean AUC) and RGB-only U-Net (`+8.0%` Clean AUC).
2. **Resilience Under Messaging Compression:** Under Telegram Q78 and heavy JPEG Q50 re-compression, Proposed Dual-Stream maintains `0.936–0.950` AUC and `0.864–0.878` Pixel F1 (`n=100`).
3. **Messenger Downscaling Bottleneck:** Messenger (960px, Q65) degrades high-frequency DCT/noise cues and increases FPR (`45–46%`), pointing to resolution-aware domain adaptation as future work.
4. **Zero-Privacy-Risk Evaluation:** All synthetic experiments and qualitative figures use anonymized templates with 0% real customer records.
