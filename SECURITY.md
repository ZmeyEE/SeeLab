# 安全政策

SeeLab 是個人開發、供學習與教育使用的開源專案，沒有專職的安全團隊，但我會認真看待回報。

## 回報弱點

請用 GitHub 的私密回報：到這個倉庫的 **Security** 分頁，按 **Report a vulnerability**。請不要直接公開開 issue，以免在修好之前讓別人受影響。
回報時請附上：發生了什麼事、怎麼重現、影響範圍。我會盡快回覆，但沒有固定的回覆時限。

## 範圍

| 在範圍內 | 不在範圍內 |
|---|---|
| 開啟一個專案檔或下載一個項目就造成程式碼執行、檔案被改寫或資料外洩 | 你自己放進去的自訂模組（`.py`）做的事：它本來就會以相同權限執行 |
| 下載驗證可以被繞過 | 載入不信任的 `.pt` 模型檔（pickle 格式）造成的後果，這是模型格式本身的性質，說明裡已警告 |
| 程式在使用者不知情下連網或傳送資料 | 第三方套件本身的弱點（請回報給它們的專案；我會在知道後更新固定的版本） |

## 目前的設計

- 程式只在使用者按下「安裝」或「下載」時連網，連線的網站列在 README 的「安全與隱私」。「一鍵下載全部」也是：它先列出要裝的項目與大概大小，使用者確認後才開始。
- 沒有遙測；Hugging Face 與 Ultralytics 的匿名回報都已關閉。
- 設定、下載與各套件的狀態都放在程式旁的 `data` 資料夾。
- 下載的模型與範例檔用固定的 sha256 驗證；pip 功能包的版本固定，但沒有逐一固定雜湊，這是已知限制。
- exe 沒有數位簽章。

## English summary

Please report vulnerabilities privately through GitHub's "Report a vulnerability" button on the Security tab rather than a public issue.
SeeLab sends no telemetry and contacts the network only when you start a download in the Extension Center. Untrusted `.pt` model files and custom `.py` modules can run code by design, so only load files you trust.
