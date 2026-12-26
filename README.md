# ISIC 2024 皮膚癌偵測：CNN + GBDT Stacking（G4 第二部分）

ISIC 2024 – Skin Cancer Detection with 3D-TBP｜深度學習 CGUDL 2026 Fall｜第 4 組（G4）

本 repo 為書面報告「第二部分：Checkpoint 3 口頭報告採用版本」（B1～B10 章）對應的程式碼，由 B1329021 陳彥斌、B1329043 陳昕揚負責，也是 Week 16 口頭報告使用的 Checkpoint 3 版本。
第一部分（葉馨、林子軒、王靖妤）的程式碼另外放在：https://github.com/Jefflin666/Message-analysis

> 本 repo 的 Exp6、Exp7 與第一部分同名的實驗不同：
> **Exp6 = Exp4 + img_score**，**Exp7 = Exp6 + img_score_pnorm + img_score_prank**（皆為把 CNN 分數加入 GBDT 的 Stacking）。

## 方法概要

1. **表格模型（CP1–CP2，Exp1～Exp4）**：243 個 Metadata 特徵（原始欄位、31 個組合特徵、病人相對「醜小鴨」特徵），LightGBM + CatBoost + XGBoost 平均；5 折 × 3 seeds × 3 模型 = 45 個模型，訓練折下採樣 1:100。
2. **影像模型（CNN v2）**：timm EfficientNet-B0（ImageNet 預訓練），224 × 224，15 epochs，AdamW（lr 2e-4）+ OneCycleLR，AMP，每個 epoch 重抽 1:20，TTA（原圖、左右翻、上下翻）。
3. **Stacking**：CNN 的五折 OOF 分數 `img_score` 與兩個影像醜小鴨特徵加入 GBDT。CNN 與 GBDT 使用同一個 `StratifiedGroupKFold(5, shuffle=True, random_state=42)`（依 `patient_id` 分組），並以 `assert` 檢查切法一致，避免資料洩漏。

## 檔案說明

| 檔案 | 內容 | Kaggle 原始 notebook |
|---|---|---|
| `notebooks/00_cp2_tabular_baseline_Exp1-4.ipynb` | CP1–CP2 表格模型 Exp1～Exp4 | notebook143568c091 |
| `notebooks/01_cnn_efficientnet_b0_v2.ipynb` | CNN v2 五折訓練，輸出 `cnn_oof.csv`、`effb0_fold0~4.pth`、`cnn_config.json` | notebook005e11ed14 |
| `notebooks/02_stacking_Exp6_submit.ipynb` | Exp4 / Exp6 / Exp7 訓練，提交 Exp6 | notebookc053de784d（V2B） |
| `notebooks/03_stacking_Exp7_submit_final.ipynb` | 同上，提交 Exp7（最終版本） | notebookc053de784d（BEXP7） |
| `notebooks/04_verify_fold_bootstrap.ipynb` | 逐折配對比較、病人層級 bootstrap 95% CI | notebook065408024c |
| `notebooks/05_verify_exp5_age_features.ipynb` | Exp5 年齡相對特徵延伸驗證（資料檢查、換種子、對照組） | notebook4451aab1d8 |
| `results/` | CP2 結果表與各 notebook 輸出的圖 | — |
| `requirements.txt` | 主要套件（Kaggle 環境皆已內建） | — |

## 執行順序（Kaggle）

1. `01`：Accelerator 選 GPU（T4），Internet 開啟（下載 ImageNet 權重）；Add Input → Competitions → ISIC 2024。
2. `02` / `03`：Add Input 加入 ISIC 2024 競賽資料與 `01` 的輸出；GPU，**Internet 關閉**（競賽規定），直接 Submit。
3. `04`：CPU 即可，需加入 `01` 的輸出（使用 `cnn_oof.csv`）。
4. `00`、`05`：CPU 即可，只需競賽資料。

模型權重（`.pth`）與競賽資料檔案較大且受競賽規則限制，未放入本 repo，請依上述步驟在 Kaggle 重新產生。

## 套件

Python 3、PyTorch、timm、torchvision、LightGBM、CatBoost、XGBoost、scikit-learn、pandas、numpy、h5py、Pillow、matplotlib（見 `requirements.txt`，Kaggle Notebook 預設環境皆已安裝）。

## 主要結果

| 版本 | OOF pAUC | Kaggle Private | Kaggle Public |
|---|---|---|---|
| CNN v1 單獨（160 px） | 0.11723 | — | — |
| CNN v2 單獨（224 px、TTA） | 0.14225 | — | — |
| Exp4 表格（CP1/CP2） | 0.17204 | 0.16145 | 0.18016 |
| Exp6 表格＋img_score | 0.17644 | 0.16596 | 0.18015 |
| **Exp7 ＋影像醜小鴨（最終）** | **0.17689** | **0.16561** | **0.18034** |

- Exp7 − Exp4：5/5 折進步；病人層級 bootstrap（500 次）95% CI [0.00121, 0.00889]。
- Kaggle 分數皆為逾期提交（Late Submission），沒有正式排名。

## 組員分工（第二部分）

| 組員 | 負責內容 |
|---|---|
| B1329021 陳彥斌 | CNN 影像模型訓練與 v1 → v2 優化；Stacking 串接、防洩漏檢查與影像醜小鴨特徵（Exp6、Exp7）；最終推論與 Kaggle 提交 |
| B1329043 陳昕揚 | 結果分析與驗證：Kaggle 成績比較、逐折配對比較與病人層級 bootstrap、年齡相對特徵延伸驗證；與第一部分排名融合的比較分析 |

## AI 使用聲明

`01`～`05` 的程式碼由 Claude（Anthropic）協助撰寫，notebook 開頭與程式註解已依課程 AI 使用規範標註；實驗設計、執行與結果判讀由組員完成。
