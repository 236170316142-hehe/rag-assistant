## Firebase Setup

This app uses Firebase on the backend through the Firebase Admin SDK.

### What Firebase is used for

- Firebase Storage: stores uploaded source files and generated images
- Cloud Firestore: stores session metadata and file metadata

MongoDB is still used for chunk storage, embeddings, and retrieval.

### 1. Create a Firebase project

1. Open Firebase Console.
2. Create or choose a project.
3. Enable Firestore.
4. Enable Storage.

### 2. Create a service account key

1. Open Project Settings.
2. Go to `Service accounts`.
3. Click `Generate new private key`.
4. Download the JSON file.
5. Save it somewhere on your machine, for example:

```text
C:\Users\Vidhi\Downloads\rag-assistant\firebase-service-account.json
```

### 3. Find your storage bucket

In Firebase Storage, your bucket usually looks like:

```text
your-project-id.appspot.com
```

### 4. Add these values to `.env`

```env
FIREBASE_CREDENTIALS="C:\Users\Vidhi\Downloads\rag-assistant\firebase-service-account.json"
FIREBASE_STORAGE_BUCKET="your-project-id.appspot.com"
```

### 5. Install dependencies

```powershell
pip install -r requirements.txt
```

### 6. Restart the app

```powershell
python app.py
```

At startup you should see:

```text
Firebase enabled: yes
```

### What happens after setup

- Uploaded files are copied to Firebase Storage
- Generated images are copied to Firebase Storage
- Session metadata is written to Firestore under `rag_sessions`
- Retrieval still happens from MongoDB
