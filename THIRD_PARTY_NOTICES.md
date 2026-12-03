# 第三方授權聲明

SeeLab 本身以 GPL-3.0-or-later 釋出，全文見 `LICENSE`。本檔列出 SeeLab 使用的第三方軟體與它們的授權。
版本與授權取自開發環境實際安裝套件的 metadata；各專案的授權全文以它們自己的發行內容為準。

## 1. 內含在 exe 的核心元件

exe 資料夾（`_internal\`）內，各套件的授權全文放在它自己的 `*.dist-info` 資料夾。

| 專案 | 版本 | 授權 | 備註 |
|---|---|---|---|
| PyQt6 | 6.11.0 | GPL-3.0-only | SeeLab 因為綁了它，整體要以 GPL-3.0 相容的授權散布 |
| PyQt6-Qt6（Qt） | 6.11.0 | LGPL-3.0 | Qt 函式庫本體，動態連結 |
| PyQt6_sip | 13.11.1 | BSD-2-Clause | |
| opencv-contrib-python | 4.10.0.84 | Apache-2.0 | 二進位內含 FFmpeg 等第三方元件，授權見 `opencv_contrib_python-*.dist-info\LICENSE-3RD-PARTY.txt` |
| numpy | 2.5.5 | BSD-3-Clause 等 | 授權全文見 `numpy-*.dist-info\licenses\` |
| Pillow | 13.0.0 | MIT-CMU | |
| mss | 10.1.0 | MIT | |
| pip | 26.3 | MIT | 擴充中心安裝功能包時使用 |
| attrs | 26.1.0 | MIT | |
| Python | 3.12 | PSF-2.0 | 標準函式庫與直譯器 |
| PyInstaller（啟動程式） | 6.19.0 | GPL-2.0 以上，附例外條款 | 例外條款允許用它打包並散布任何授權的程式 |

目前的 exe 也帶著 opencv-python 4.8.1.78（Apache-2.0）的資訊，因為開發環境同時裝了兩個 OpenCV 套件，待移除重複安裝後會消失。

## 2. 使用者從擴充中心自行下載的功能包

下列套件**不在** SeeLab 的散布內容裡，使用者在自己的電腦上按「安裝」才會下載，授權由使用者與各專案之間適用。

| 專案 | 版本 | 授權 | 備註 |
|---|---|---|---|
| ultralytics | 8.4.225 | AGPL-3.0 | YOLO 系列；官方預訓練權重同樣是 AGPL-3.0。若你散布含它的程式，或把它放在網路服務裡，要遵守 AGPL-3.0 |
| mediapipe | 1.2.3 | Apache-2.0 | |
| rapidocr-onnxruntime | 1.4.4 | Apache-2.0 | |
| zxing-cpp | 3.2.0.post1 | Apache-2.0 | |
| scikit-image | 0.26.0 | BSD-3-Clause | |
| torch | 2.5.1 | BSD-3-Clause | CPU 與 CUDA 兩種版本 |
| transformers | 4.57.6 | Apache-2.0 | |
| huggingface_hub | 0.36.2 | Apache-2.0 | |
| supervision | 0.32.3 | MIT | |
| trackers | 2.7.1 | Apache-2.0 | |
| imagehash | 4.3.2 | BSD-2-Clause | |
| timm | 1.0.31 | Apache-2.0 | |
| onnxruntime | 1.31.1 | MIT | |

模型與範例素材由擴充中心下載，授權各不相同，列在擴充中心的「授權」欄；商業用途請逐一確認。
範例照片（公車、足球員）是 Ultralytics 官方的範例圖，不放在本專案裡。

## 3. 只在開發時使用，不散布

| 專案 | 版本 | 授權 | 用途 |
|---|---|---|---|
| PyInstaller | 6.19.0 | GPL-2.0 以上，附例外條款 | 打包 exe |
| python-docx | 1.2.0 | MIT | 產生開發文件 |
| matplotlib | 3.10.8 | Matplotlib License（PSF 類） | 產生文件用的圖 |

## 4. 使用的規格與公式

- OKLab 的轉換矩陣來自 Björn Ottosson 的參考程式（bottosson.github.io/posts/oklab）。
- CIEDE2000 依 Sharma、Wu、Dalal（2005）的實作說明寫成，測試用 scikit-image（BSD-3-Clause）交叉比對。
