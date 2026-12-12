# Firebase 設定與安全規則教學（Google 一鍵登入 + GitHub Pages）

本教學帶你在 **5 分鐘內**完成免費版 Google Firebase（Spark 方案）設定，讓 `index.html` 的「Google 帳號一鍵登入」、「管理者預測編輯發布」與「會員即時討論留言區」正式啟用。

---

## 步驟一：建立 Firebase 專案與網頁應用程式

1. 前往 [Firebase Console](https://console.firebase.google.com/) 並使用 Google 帳號登入。
2. 點擊 **「建立專案 (Create a project)」**，輸入專案名稱（例如 `stock-006208-dashboard`）並完成建立。
3. 進入專案總覽頁後，點擊頁面中央的 **網頁圖示 `</>`** 新增 Web 應用程式。
4. 輸入應用程式暱稱（例如 `006208-web`），點 **「註冊應用程式」**。
5. 複製畫面顯示的 `firebaseConfig` 中 6 個設定值：
   `apiKey`、`authDomain`、`projectId`、`storageBucket`、`messagingSenderId`、`appId`。

---

## 步驟二：貼上 `ADMIN_EMAIL` 與 `FIREBASE_CONFIG` 到 `index.html` 最上方

開啟專案根目錄的 **`index.html`**，在檔案最上方（約第 9～28 行 `<!-- FIREBASE_CONFIG_START -->` 區塊）直接替換成你自己的管理者 Gmail 與 Firebase 設定值：

```javascript
const ADMIN_EMAIL = "你的管理者信箱@gmail.com"; // ← 改成你的管理者 Gmail

const FIREBASE_CONFIG = {
  apiKey: "AIzaSy...",
  authDomain: "你的專案.firebaseapp.com",
  projectId: "你的專案ID",
  storageBucket: "你的專案.firebasestorage.app",
  messagingSenderId: "1234567890",
  appId: "1:1234567890:web:abcdef..."
};
```

> **自動保留設定**：日後若重新執行 `build_static_report.py` 或 `update_index_html.bat` 更新 006208 盤後資料，程式會自動保留你在 `index.html` 填好的 `ADMIN_EMAIL` 與 `FIREBASE_CONFIG`，不需重複貼上。

---

## 步驟三：開啟 Authentication「Google 帳號登入」與授權網域

1. 在 Firebase Console 左側選單點選 **「建構 (Build)」→「Authentication」** → 點 **「開始使用 (Get started)」**。
2. 切換到 **「Sign-in method（登入方式）」** 分頁 → 點選 **「Google」**：
   - 開啟右上角 **「啟用 (Enable)」** 開關。
   - 選擇專案支援電子郵件（你的 Gmail）。
   - 點擊 **「儲存 (Save)」**。
3. **（GitHub Pages 必做）** 切換到 **「Settings（設定）」→「Authorized domains（已授權網域）」**：
   - 點擊 **「新增網域 (Add domain)」**，加入你的 GitHub Pages 網域（例如 `你的帳號.github.io`）。
   - 若本機測試，`localhost` 預設已在授權清單內（注意：Google 彈窗登入需透過 `https://` 或 `http://localhost` 開啟，直接雙擊 `file://` 開啟無法執行 Google OAuth 彈窗）。

---

## 步驟四：建立 Cloud Firestore 資料庫

1. 在 Firebase Console 左側選單點選 **「建構 (Build)」→「Firestore Database」** → 點 **「建立資料庫 (Create database)」**。
2. 資料庫位置建議選擇 **`asia-east1`（台灣）** 或 `asia-northeast1`（東京）。
3. 安全規則先選 **「以正式版模式啟動 (Start in production mode)」** → 點 **「建立」**。
   （不需手動建立集合，第一次發布預測或留言時會自動建立 `predictions` 與 `comments` 集合。）

---

## 步驟五：套用安全的 Firestore 讀寫規則（Security Rules）

切到 Firestore 上方的 **「規則 (Rules)」** 分頁，整段貼上以下規則（**記得將 `"你的管理者信箱@gmail.com"` 改成你自己的管理者 Gmail**），最後點 **「發佈 (Publish)」**：

```javascript
rules_version = '2';
service cloud.firestore {
  match /databases/{database}/documents {

    // 嚴格驗證是否為已認證之指定管理者 Gmail
    function isAdmin() {
      return request.auth != null
        && request.auth.token.email_verified == true
        && request.auth.token.email == "magic125@gmail.com";
    }

    // 1. 站長預測紀錄（predictions）
    // 所有人皆可公開讀取；僅 ADMIN_EMAIL 能新增、修改或刪除
    match /predictions/{docId} {
      allow read: if true;
      allow create, update: if isAdmin()
        && request.resource.data.period in ['next_day', 'next_week', 'next_month']
        && request.resource.data.baseDate is string
        && request.resource.data.direction in ['看漲', '看跌', '盤整']
        && request.resource.data.content is string
        && request.resource.data.content.size() > 0
        && request.resource.data.content.size() <= 3000;
      allow delete: if isAdmin();
    }

    // 2. 會員討論留言區（comments）
    // 所有人皆可公開讀取；任何已登入 Google 使用者可新增留言；
    // 僅「留言本人」或「管理者」可以刪除留言，不開放竄改他人留言
    match /comments/{docId} {
      allow read: if true;
      allow create: if request.auth != null
        && request.resource.data.uid == request.auth.uid
        && request.resource.data.nickname is string
        && request.resource.data.nickname.size() > 0
        && request.resource.data.nickname.size() <= 30
        && request.resource.data.content is string
        && request.resource.data.content.size() > 0
        && request.resource.data.content.size() <= 1000;
      allow update: if false;
      allow delete: if isAdmin()
        || (request.auth != null && resource.data.uid == request.auth.uid);
    }
  }
}
```

---

## 步驟六：上傳至 GitHub Pages

1. 將 **`index.html`** 上傳至你的 GitHub Repository 根目錄。
2. 到 GitHub Repository 的 **Settings → Pages → Build and deployment**，Branch 選擇 `main`、資料夾選 `/ (root)` 並儲存。
3. 等待約 1 分鐘開啟 `https://你的帳號.github.io/你的倉庫名稱/` 即可開始使用 Google 一鍵登入、編輯預測與即時討論區！
