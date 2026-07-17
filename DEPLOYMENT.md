# Deployment Guide — Get a Public Link

This turns your local project into a website anyone can visit and use, via
**Hugging Face Spaces** (free, and built specifically for hosting exactly
this kind of PyTorch + Streamlit demo).

## Prerequisite

You must have already run `python src/train.py` successfully and have a
file at `checkpoints/best_model.pt`. Check it exists:

```bash
ls -la checkpoints/best_model.pt
```

If it's not there, go finish training first (see main README.md) — nothing
below will work without it.

---

## Step 0 — Set up MongoDB Atlas (for user login)

The app now has a login/signup system (`app/auth.py`), backed by MongoDB.
Since Hugging Face Spaces wipes local storage on every restart, we use a free
cloud-hosted MongoDB instead of a local one.

1. Go to https://www.mongodb.com/cloud/atlas/register and create a free account.
2. When prompted to create a cluster, choose the **free M0 tier**.
3. Under **Database Access** (left sidebar), create a database user:
   pick a username and password (Atlas can generate a secure password for
   you — save it somewhere safe, you'll need it in a moment).
4. Under **Network Access** (left sidebar), click **Add IP Address** →
   **Allow Access from Anywhere** (`0.0.0.0/0`). This is fine for a small
   demo project; for anything storing sensitive real data you'd restrict
   this properly.
5. Go to your cluster → **Connect** → **Drivers** → copy the connection
   string. It looks like:
   ```
   mongodb+srv://<username>:<password>@cluster0.xxxxx.mongodb.net/?retryWrites=true&w=majority
   ```
6. Replace `<username>` and `<password>` with the database user you created
   in step 3.

**Test it locally first**, before deploying anywhere:

```bash
# Windows cmd:
set MONGODB_URI=mongodb+srv://youruser:yourpass@cluster0.xxxxx.mongodb.net/?retryWrites=true&w=majority
# Windows PowerShell:
$env:MONGODB_URI="mongodb+srv://youruser:yourpass@cluster0.xxxxx.mongodb.net/?retryWrites=true&w=majority"
# Mac/Linux:
export MONGODB_URI="mongodb+srv://youruser:yourpass@cluster0.xxxxx.mongodb.net/?retryWrites=true&w=majority"

cd app
streamlit run app.py
```

Try signing up for an account in the app. If it works, you'll see a new
`lung_classifier` database with a `users` collection appear in your Atlas
dashboard under **Browse Collections**.

**Never commit your connection string (with password) to git.** It only
ever lives in an environment variable / secret, never in a file.

---

## Step 1 — Create a Hugging Face account

Go to https://huggingface.co/join (free).

## Step 2 — Create a new Space

1. Go to https://huggingface.co/new-space
2. **Space name**: e.g. `lung-disease-classifier`
3. **License**: pick anything (e.g. MIT)
4. **Select the Space SDK**: choose **Streamlit**
5. **Space hardware**: leave as the free "CPU basic" tier
6. Click **Create Space**

You'll land on an empty repo page with git clone instructions.

## Step 3 — Install git-lfs (handles the large model file)

Model checkpoint files are too big for normal git. Install git-lfs once:

- **Windows**: download and run the installer from https://git-lfs.com
- **Mac**: `brew install git-lfs`
- **Linux**: `sudo apt install git-lfs`

Then, one-time setup:
```bash
git lfs install
```

## Step 4 — Clone your new Space and copy the project in

```bash
git clone https://huggingface.co/spaces/YOUR_USERNAME/lung-disease-classifier
cd lung-disease-classifier
```

Copy these from your project folder into this cloned folder:
```
src/                       (entire folder)
app/                       (entire folder)
checkpoints/best_model.pt  (your trained model)
requirements.txt   <- replace with requirements-cpu.txt content, see below
.gitattributes
```

Rename `HUGGINGFACE_README.md` to `README.md` (overwriting the empty one HF
Spaces created) — this file's top section tells Hugging Face how to launch
your app, so it must be named exactly `README.md`.

For `requirements.txt`, use the CPU-only version (Spaces' free tier has no
GPU, so this avoids downloading unnecessary large GPU packages):
```bash
cp requirements-cpu.txt requirements.txt
```

## Step 5 — Track the model file with git-lfs, then push

```bash
git lfs track "*.pt"
git add .gitattributes
git add .
git commit -m "Initial deployment"
git push
```

You'll be asked to log in — use your Hugging Face username and an **access
token** (not your password): generate one at
https://huggingface.co/settings/tokens (role: "write").

## Step 5.5 — Add your MongoDB URI as a Space secret

On your Space's page on huggingface.co: **Settings** → **Repository secrets**
→ **New secret**.
- Name: `MONGODB_URI`
- Value: your full connection string from Step 0

This makes it available to the app as an environment variable at runtime,
without ever appearing in your code or git history.

## Step 6 — Wait for the build

Go back to your Space's page on huggingface.co. It will show "Building" —
takes a few minutes (installing PyTorch etc.). Once it says "Running", your
app is live at:

```
https://huggingface.co/spaces/YOUR_USERNAME/lung-disease-classifier
```

Share that link with anyone — they can upload an X-ray and get a prediction,
no installation needed on their end.

---

## Updating it later

Whenever you retrain a better model or improve the code:
```bash
cd lung-disease-classifier   # your cloned Space folder
# copy over updated files
git add .
git commit -m "Update model"
git push
```
The Space automatically rebuilds.

---

## Alternative: Streamlit Community Cloud

If you'd rather use GitHub (which you likely already have set up):

1. Push your project to a **public GitHub repo** (model file included — GitHub
   allows files up to 100MB without extra setup; if yours is bigger, use
   [Git LFS on GitHub](https://git-lfs.com) the same way as above).
2. Go to https://share.streamlit.io → **New app** → connect your GitHub repo.
3. Set **Main file path** to `app/app.py`.
4. Deploy. You'll get a link like `https://your-app-name.streamlit.app`.

Hugging Face Spaces is generally the smoother option for this project
specifically because of the large model file.

---

## Troubleshooting

- **Build fails with "out of memory"**: your model or dependencies are too
  heavy for the free CPU tier's RAM. Try reducing `PRIMARY_NUM_CAPS` in
  `config.py` and retraining a smaller model, or request a paid tier.
- **App loads but errors on upload**: check the Space's build "Logs" tab —
  it shows the same Python traceback you'd see locally.
- **"No trained model found" message on the live app**: `checkpoints/best_model.pt`
  didn't get pushed correctly — check `git lfs status` and that the file
  shows up under the "Files" tab of your Space on huggingface.co.
