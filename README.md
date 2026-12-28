# Metric Playground

An interactive guide to the evaluation metrics used in medical imaging AI. Change the predictions and watch the scores.

| Tab | What you move | Scores |
|---|---|---|
| Classification | patients, cut-off, how common the disease is, a 3-class table | accuracy, balanced accuracy, recall, specificity, precision, NPV, false positive and negative rates, F1 (macro, micro, weighted), MCC, kappa, ROC-AUC, PR-AUC, Brier, ECE |
| Segmentation | both masks: move, draw, erase, shrink and grow, or start empty | Dice, IoU, precision, recall, pixel accuracy, HD, HD95, ASSD, surface Dice, size difference |
| Detection | boxes and their confidence | precision, recall, F1, IoU, mAP@50, mAP@75, mAP@50:95, FROC, per-image sensitivity, specificity and ROC-AUC |
| Regression | dots | MAE, MSE, RMSE, MAPE, R², Pearson, Spearman, CCC, Bland-Altman |
| Image similarity | brightness, blur, noise, rotation and more | MSE, PSNR, SSIM, NCC, aHash, dHash, pHash, wHash |
| Check your numbers | a number checker, average or pooled scores, test set size, common pitfalls | tells you when scores contradict each other |

Each score has its formula with live numbers and Python code to copy. Confusion matrices light up the cells a score uses, and segmentation scores are drawn as fractions of the actual and predicted masks. Every chart has a "How to read this", and "Where did TN go?" in the Detection tab explains why true negatives can't be counted for boxes.

**Per-box confusion matrix:** boxes are matched within their class first, as in AP. What is left is matched again without the class, which gives the "wrong class" cells.

 Each tab has examples that fool a metric, and advice on which one to use.

## Run it

It is a plain web page with no build step. Put the files on any host, such as GitHub Pages, or run `python3 -m http.server` in this folder and open http://localhost:8000.

## How the formulas were checked

`metrics.js` was compared with scikit-learn, SciPy, MedPy, MONAI, pycocotools, scikit-image and ImageHash on 1,270 random cases. The one difference: dHash was 1 bit off in 1 of 120 images, because of rounding. The Python code shown on the page was also run on the page's own examples and gave the same numbers.

The number checker was given more than 53,000 made-up but real result sets, rounded to 2 to 4 decimals, and never reported a contradiction that wasn't there. A pass doesn't prove that numbers are right.

## Please note

This is a playground, not a lab. Learn here, then use an established library for real results.

## Credits

Built by Siam Tahsin Bhuiyan. Chest X-rays: NIH Clinical Center (Wang et al., CVPR 2017). Fonts: Gabarito and Atkinson Hyperlegible Next, SIL Open Font License (see `f/`). Code: MIT License.
