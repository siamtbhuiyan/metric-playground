# Metric Playground

An interactive guide to the evaluation metrics used in medical imaging AI. Change the predictions and watch the scores.

**Website:** https://siamtbhuiyan.github.io/metric-playground/

| Tab | Metrics |
|---|---|
| Classification | Accuracy, balanced accuracy, recall, specificity, precision, NPV, FPR, FNR, F1, MCC, Cohen's kappa, ROC-AUC, PR-AUC, Brier score, ECE |
| Segmentation | Dice, IoU, precision, recall, pixel accuracy, HD, HD95, ASSD, surface Dice, size difference |
| Detection | Precision, recall, F1, IoU, mAP@50, mAP@75, mAP@50:95, FROC, per-image sensitivity, specificity and ROC-AUC |
| Regression | MAE, MSE, RMSE, MAPE, R², Pearson, Spearman, CCC, Bland-Altman |
| Image similarity | MSE, PSNR, SSIM, NCC, aHash, dHash, pHash, wHash |
| Check your numbers | Finds scores that contradict each other, and covers common mistakes |

Each metric has its formula, a short explanation and Python code. Each task also has examples where the metrics can mislead.

The formulas were checked against scikit-learn, SciPy, MedPy, MONAI, pycocotools, scikit-image and ImageHash.

This is a playground, not a lab. Learn here, then use an established library for real results.

## Credits

Built by [Siam Tahsin Bhuiyan](https://siamtbhuiyan.github.io).

- Chest X-rays: NIH Clinical Center (Wang et al., CVPR 2017)
- Fonts: Gabarito and Atkinson Hyperlegible Next (SIL Open Font License)

Code: MIT License
