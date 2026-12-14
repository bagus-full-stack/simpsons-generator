# 🍩 Simpsons AI Generator

![Project Status](https://img.shields.io/badge/Status-Completed-success) ![Stack](https://img.shields.io/badge/Stack-FullStack-blue) ![AI Model](https://img.shields.io/badge/AI-Stable%20Diffusion-orange) ![License](https://img.shields.io/badge/License-MIT-green)

Une application Full-Stack complète permettant de générer des images dans le style des **Simpsons**, de **South Park** ou de **Naruto** en utilisant l'intelligence artificielle générative. Le style se choisit en premier ; l'interface prend la couleur, la police et le fond de l'anime choisi.

Le projet combine un **Backend Python (FastAPI)** puissant utilisant Stable Diffusion 1.5 (LoRA, LCM, ControlNet, Inpainting) et un **Frontend moderne (Next.js)** offrant une expérience utilisateur fluide avec galerie, caméra et éditeur graphique.

---

## ✨ Fonctionnalités Principales

### 🎨 Modes de Génération

1.  **🔵 Texte-vers-Image :** Générez des personnages Simpsons à partir d'une simple description textuelle.
2.  **🟣 Image-vers-Image (Img2Img) :** Transformez vos photos (upload ou selfie webcam) en personnages jaunes tout en gardant les traits du visage.
3.  **🔴 Structure (ControlNet Canny) :** Capturez les contours d'un objet ou d'une pose spécifique pour forcer l'IA à respecter la composition exacte de l'image source.
4.  **🟢 Édition (Inpainting) :** Utilisez la "Gomme Magique" pour redessiner une partie spécifique de l'image (ex: ajouter un chapeau, changer la coiffure) sans toucher au reste.

### 🚀 Performance & UX

* **⚡ Mode Turbo (LCM-LoRA) :** Génération ultra-rapide (~1 seconde) pour des itérations rapides.
* **📷 Caméra Intégrée :** Prenez des photos directement depuis l'interface (Mobile & Desktop).
* **🖼️ Galerie Complète :** Historique de session persistant, pagination, zoom HD, téléchargement et suppression.
* **🖌️ Éditeur Canvas :** Pinceau ajustable avec curseur précis pour créer des masques de retouche.

---

## 🛠️ Stack Technique

### Backend (Python)
* **Framework :** FastAPI (API REST asynchrone).
* **Core IA :** PyTorch (CUDA), Diffusers (Hugging Face).
* **Modèles :**
    * Stable Diffusion 1.5 (`stable-diffusion-v1-5/stable-diffusion-v1-5`, 512x512, comme `simpsonGenerator_FIXED.ipynb`).
    * LoRA personnalisé (Style Simpsons, entraîné avec `simpsonGenerator_FIXED.ipynb` sur base SD1.5, appliqué à 0.4).
    * Deux LoRA supplémentaires, `southpark_lora.safetensors` et `naruto_lora.safetensors` (SD1.5, rang 32, 3000 steps, entraînés avec `training/train_simpsons_lora.py` sur Kaggle ; Naruto : `lambda/naruto-blip-captions`). Les trois sont chargés au démarrage comme adaptateurs `simpsons`, `southpark` et `naruto` ; seul celui du `style` demandé a un poids (`LORA_SCALE`), les autres sont à 0.
    * Mode texte : prompt, negative prompt, 30 steps et guidance 7.5 du notebook `simpsonGenerator_FIXED.ipynb`, avec trois améliorations de qualité : scheduler `DPMSolverMultistep` + sigmas Karras, VAE `stabilityai/sd-vae-ft-mse`, et « hires fix » (upscale x1.5 puis img2img à 0.4, réglable via `HIRES_FIX`, `HIRES_SCALE`, `HIRES_STRENGTH` ; désactivé en turbo).
    * LCM-LoRA SD1.5 (Accélération Latent Consistency).
    * ControlNet Canny SD1.5 (Détection de contours).
* **Traitement d'image :** OpenCV, PIL, NumPy.

### Frontend (TypeScript)
* **Framework :** Next.js 16 (App Router).
* **Styling :** Tailwind CSS (Design Responsive & Thème Simpson).
* **Icônes :** Lucide React.
* **Interactions :** Canvas API (Dessin), MediaDevices API (Webcam).

---

## 📋 Prérequis

* **Système :** Windows (recommandé) ou Linux.
* **GPU :** Carte graphique NVIDIA recommandée (min 4-6Go VRAM pour SD1.5) avec pilotes à jour.
* **Logiciels :**
    * **Python 3.10** (Impératif pour la compatibilité des dépendances IA).
    * **Node.js** (v18 ou supérieur).

---

## ⚙️ Installation

### 1. Backend (API)

Ouvrez un terminal dans le dossier `simpsonsGenerator` :

```bash
# 1. Créer un environnement virtuel avec Python 3.10
python -m venv .venv

# 2. Activer l'environnement (Windows)
.venv\Scripts\activate
# (Sur Mac/Linux : source .venv/bin/activate)

# 3. Installer PyTorch avec support CUDA (GPU)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 4. Installer les dépendances du projet
pip install -r requirements.txt

# 5. Copier la config d'exemple et l'ajuster si besoin (CORS, clé API, stockage...)
copy .env.example .env

# 6. Lancer l'API
uvicorn app.main:app --reload
```

Par défaut (`QUEUE_BACKEND=inline` dans `.env.example`), tout tourne dans un seul
process, sans dépendance externe : la génération s'exécute dans un thread dédié, un job à
la fois. Les autres attendent en file et l'API répond tout de suite avec le statut `queued`.

### 2. Backend (Docker, alternative à l'étape 1)

Si vous préférez ne pas installer Python/CUDA en local (nécessite le NVIDIA
Container Toolkit pour exposer le GPU au conteneur) :

```bash
# API seule, file inline (même comportement que uvicorn ci-dessus)
docker compose up --build
```

Pour activer la file d'attente asynchrone (Redis + Postgres + worker séparé,
scalable indépendamment de l'API) :

```bash
docker compose --profile async up --build
```

**Mode normal (défaut)** : un seul conteneur `api`. La génération tourne dans
le process de l'API elle-même (`QUEUE_BACKEND=inline`), et l'historique des
jobs est stocké en SQLite local au conteneur (`DATABASE_URL=sqlite:///./app.db`).
Aucune dépendance externe. Simple : un seul GPU/process traite les
jobs un par un (file d'attente en mémoire), sans vraie parallélisation.

**Mode `--profile async`** : quatre conteneurs (`api`, `worker`, `redis`,
`postgres`). L'API dépose le job dans une file Redis (`QUEUE_BACKEND=rq`) et
répond immédiatement sans attendre la génération ; un conteneur `worker`
séparé consomme la file et exécute la génération sur son propre GPU.
L'historique des jobs passe sur Postgres partagé (`DATABASE_URL=postgresql+psycopg2://...`)
plutôt que SQLite, car `api` et `worker` sont deux conteneurs distincts qui
doivent voir le même état des jobs. Permet de scaler en lançant plusieurs
`worker` en parallèle pour traiter la file plus vite, sans toucher à l'API.
Dans ce mode l'API ne charge aucun modèle (elle n'utilise pas la VRAM) : seul le `worker` charge SD1.5.

Redis et Postgres ne publient aucun port vers l'hôte (RQ désérialise du pickle : ils ne doivent pas
être joignables hors du réseau Docker).

**Comportement de l'API**
- Limites : `steps` de 1 à 75, description de 300 caractères, image de 8 Mo (erreur 422 ou 413 sinon). Un fichier qui n'est pas une image est refusé en 422 ; son nom est ignoré.
- `GET /jobs` ne renvoie que les jobs terminés créés avec le même en-tête `X-Client-Id` (identifiant généré par le navigateur) ; sans cet en-tête, la liste est vide. `GET /jobs/{id}` reste accessible à qui connaît l'id.
- Champ `style` (`simpsons` par défaut, `southpark` ou `naruto`) sur les 4 endpoints de création ; il est stocké dans le job et renvoyé par `GET /jobs`. Un style dont le LoRA n'est pas chargé fait échouer le job. `LORA_SCALE` (0.4) a été mesuré pour le seul LoRA Simpsons : le rendu South Park et surtout Naruto est plus faible, à régler avec `scripts.sweep_lora_scale`.
- Un prompt interdit (`MODERATION_BLOCKLIST`) est refusé tout de suite en 400, sans passer par la file.
- Avec `API_KEYS` défini, tous les endpoints `/jobs/*` (POST et GET) exigent l'en-tête `X-API-Key`.
- File pleine : au-delà de 8 jobs en attente ou en cours, un nouveau POST reçoit 503 « Serveur occupé » (`MAX_PENDING_JOBS` dans `app/routes/jobs.py`).
- Derrière un reverse proxy, mets `FORWARDED_ALLOW_IPS=<IP du proxy>` dans `.env` (voir `.env.example`) : sinon tous les
  visiteurs partagent la limite de requêtes. Pas de `*` si le port 8000 est exposé directement.
- Redémarrage (mode inline) : les jobs `queued`/`running` de l'ancien process sont marqués `failed` (« Interrompu par un redémarrage du serveur. »).
- Démarrage : le classifieur NSFW est chargé avec SD1.5, puis deux générations à vide chauffent le GPU (le premier lancement
  télécharge les modèles : Internet requis). L'API ne répond qu'une fois tout prêt : `/health` suffit comme contrôle.
- Les images d'entrée (upload, masque) sont supprimées une fois le job terminé ; seule l'image générée est gardée.
- En cas d'échec, le client reçoit un message générique ; le détail est dans les logs du serveur.
- `MODERATION_BLOCKLIST` filtre par mot entier (pluriel accepté) : « Hololive » passe, « children » est bloqué.
- Stockage S3 : `S3_BUCKET` et `S3_PUBLIC_BASE_URL` sont obligatoires (pas d'URL signée, elle expirerait dans la galerie).
- `python -m scripts.sweep_lora_scale "Homer" 1.0 0.8 0.6` compare plusieurs `LORA_SCALE` (même prompt, même seed).

Voir `.env.example` pour le détail de chaque variable (modèle, stockage
local/S3, modération, rate limit, Sentry...).

### Tests

```bash
pip install -r requirements-dev.txt
SKIP_MODEL_LOAD=1 pytest
```

---

### 3. Déploiement Coolify (VPS CPU, sans GPU)

`docker-compose.coolify.yml` construit `docker/Dockerfile.cpu` (API seule, file inline, SQLite). Dans Coolify : build pack *Docker Compose*, domaine sur le service `api` (port 8000), et les variables obligatoires `API_KEYS`, `CORS_ALLOW_ORIGINS` (URL du front) et `PUBLIC_BASE_URL` (URL publique de l'API). Les volumes nommés `generated` (images), `db_data` (SQLite) et `hf_cache` (modèles) survivent aux redéploiements. Les poids LoRA sont copiés dans l'image (`.dockerignore` ne garde que `sd15_lora`, `southpark_lora` et `naruto_lora`) : un bind mount relatif arrivait vide sur le VPS. L'image CPU n'installe pas `redis`, `rq`, `boto3` ni `psycopg2-binary` (le `Dockerfile.cpu` les filtre de `requirements.txt`) : pour activer sur le VPS le stockage S3, la file Redis ou Postgres, retire ce filtre. Les `.safetensors` passent par Git LFS ; le build échoue si l'un d'eux fait moins de 100 Ko (pointeur LFS non résolu).

Sur CPU : `HIRES_FIX=false` par défaut, une génération en mode Turbo dure ≈ 1 min 30 et ≈ 7 min en mode normal. Un push sur `master` redéploie l'app via un webhook GitHub ; le redéploiement recharge les modèles (2 à 3 min) et interrompt une génération en cours.

## 🖥️ Frontend

Le frontend vit dans son propre dépôt Git, `simpson-front/` — cloné en tant que
dossier frère de celui-ci, pas comme sous-module (voir `.gitignore`) :

```bash
cd ../simpson-front
npm install
copy .env.local.example .env.local
npm run dev
```

Le frontend ne tourne plus dans Docker : `docker compose` ne lance que l'API (et Redis/Postgres/worker avec `--profile async`).


---

# Guide d'Utilisation

Choisis d'abord ton univers (**Simpsons**, **South Park** ou **Naruto**) : la page change de couleur, de police et de fond, et les idées rapides suivent. L'interface est ensuite divisée en **4 onglets intuitifs** :

* **Texte (Bleu) :** Entrez un prompt (ex: "Elon Musk"). Utilisez les suggestions pour aller plus vite.
* **Img2Img (Violet) :** Uploadez une image ou utilisez la Caméra. Réglez la **Ressemblance** (0.75 est un bon équilibre).
* **Structure (Rose) :** Idéal pour garder une pose ou une forme d'objet. L'IA détectera les contours via *Canny*.
* **Edit / Inpainting (Vert) :** Chargez une image. Dessinez en blanc sur la zone à modifier et décrivez le changement souhaité.

> ⚡ **Mode Turbo :** Activez le bouton jaune pour générer en moins d'une seconde (qualité légèrement inférieure).

---

## 📂 Structure du Projet

```plaintext
.
├── app/                         # --- BACKEND (API) ---
│   ├── main.py                  # Point d'entrée : uvicorn app.main:app
│   ├── config.py                # Configuration (variables d'environnement)
│   ├── pipelines.py             # Chargement des pipelines Stable Diffusion
│   ├── generation.py            # Logique de génération (prompt, canny, inpaint...)
│   ├── jobs.py                  # Exécution d'un job (génération + modération + stockage)
│   ├── queue_backend.py         # File d'attente : inline (thread unique, défaut) ou Redis/RQ
│   ├── worker.py                # Worker RQ séparé : python -m app.worker
│   ├── storage.py               # Stockage des images : local (défaut) ou S3
│   ├── security.py              # Auth par clé API + rate limiting
│   ├── moderation.py            # Filtre de contenu (prompt + NSFW image)
│   ├── db.py / models_db.py     # Base de données des jobs (SQLite ou Postgres)
│   └── routes/jobs.py           # Endpoints /jobs/*
│
├── scripts/                     # sweep_lora_scale.py : compare les LORA_SCALE sur un même seed
├── tests/                       # Tests (SKIP_MODEL_LOAD=1, pas de GPU requis)
├── docker/Dockerfile            # Image API/worker (GPU, CUDA)
├── docker/Dockerfile.cpu        # Image CPU (python slim + torch CPU, ≈ 2,3 Go) pour un VPS sans GPU
├── docker-compose.coolify.yml   # Déploiement Coolify (VPS CPU, API seule, volumes persistants)
├── docker-compose.yml           # Stack locale (API, + Redis/Postgres/worker en option)
│
├── training/                    # Fine-tuning du LoRA (hors service de prod)
│   ├── train_simpsons_lora.py         # Script d'entraînement (remplace les notebooks). Dataset par défaut :
│   │                                   # CasperLD/simpsons_cartoons_with_blip_captions_512_filtered (Hugging Face, 2574 scènes avec légendes)
│   ├── extract_frames_from_videos.py  # Dataset HD alternatif : frames extraites de tes propres épisodes (ffmpeg)
│   ├── simpsonGenerator*.ipynb  # Notebooks d'origine, conservés pour référence
│   └── prompts.md               # Bibliothèque de prompts d'entraînement
│
├── simpsons_lora_results/       # Poids LoRA (Simpsons, South Park, Naruto), lus par app/pipelines.py
└── generated_simpsons/          # Stockage local des images (backend "local")
```

Le frontend (`simpson-front/`) est un **dépôt Git séparé**, cloné à côté de
celui-ci — pas un dossier de ce dépôt :

```plaintext
simpson-front/
├── app/
│   ├── page.tsx              # Interface (4 modes, galerie, caméra, éditeur)
│   └── lib/api.ts            # Client API (NEXT_PUBLIC_API_URL, polling des jobs)
├── package.json
└── tailwind.config.ts
```

---

## 🏋️ Réentraîner le LoRA sur Kaggle (2× T4)

Le LoRA livré (`sd15_lora.safetensors`) est de rang 4 (3 Mo) : le style Simpsons est faible. `training/train_simpsons_lora.py`
en entraîne un de rang 32, sur SD1.5 par défaut (la base utilisée par l'app et la démo locale).

Dans un notebook Kaggle (Accelerator : **GPU T4 x2**, Internet activé) :

```bash
!git clone https://github.com/bagus-full-stack/simpsons-generator.git
%cd simpsons-generator/training
!python train_simpsons_lora.py --install-deps --output-dir /kaggle/working/simpsons_lora_results
```

* Les 2 GPU sont détectés et utilisés automatiquement (`accelerate --multi_gpu`). Les T4 n'ont pas de bf16 : fp16.
* Défauts SD1.5 : 512 px, batch 4 par GPU, rang 32, lr 1e-4, Min-SNR 5.0, 3000 steps. Un seul GPU : `--num-processes 1`.
* Reprise après coupure de session : `--resume-from-checkpoint latest` (checkpoints toutes les 500 steps).
* Dataset par défaut : `CasperLD/simpsons_cartoons_with_blip_captions_512_filtered` (Hugging Face, 2574 scènes en 512 px,
  une légende BLIP par image). Les légendes décrivent la scène, pas les noms de personnages : prompte avec des
  descriptions (« a man in a dark suit with short brown hair »), pas avec « Elon Musk ». Autre dataset : `--dataset-id`.
  Un LoRA entraîné sur des visages sans légende (`kostastokis/simpsons-faces`) écrasait le prompt ; refais un
  `scripts.sweep_lora_scale` avec le nouveau LoRA, car un `LORA_SCALE` plus haut que 0.4 sera peut-être possible.

Utiliser le nouveau LoRA : récupérer `pytorch_lora_weights.safetensors` depuis `/kaggle/working/simpsons_lora_results/`,
le copier dans `simpsons_lora_results/` sous un autre nom (ex. `sd15_lora_r32.safetensors`, pour ne pas écraser l'ancien)
et mettre `LORA_FILE=sd15_lora_r32.safetensors` dans `.env`. Un LoRA plus fort peut demander un `LORA_SCALE` plus bas que 1.0.

**Autres animés :** même script, seul le dataset change (`--dataset-id`, colonne de légendes selon le dataset : `text` pour `lambda/naruto-blip-captions`). Copier le résultat sous `southpark_lora.safetensors` ou `naruto_lora.safetensors` ; les noms se règlent avec `SOUTHPARK_LORA_FILE` et `NARUTO_LORA_FILE`.

**Variante SDXL** (`--model-family sdxl` : 1024 px, batch 1, nettement plus lent). Le LoRA SD1.5 est incompatible avec SDXL,
et le code SDXL de l'API est dans l'historique git (`git show f653fa4^:app/pipelines.py`). Il faudrait alors
`BASE_MODEL_ID=stabilityai/stable-diffusion-xl-base-1.0`, `VAE_MODEL_ID=madebyollin/sdxl-vae-fp16-fix`,
`LCM_LORA_ID=latent-consistency/lcm-lora-sdxl`, `CONTROLNET_MODEL_ID=diffusers/controlnet-canny-sdxl-1.0`,
`IMAGE_RESOLUTION=1024`. Sur un GPU de 6 Go, SDXL ne tient pas en VRAM (offload CPU, générations lentes).

---

## 🔧 Dépannage (Troubleshooting)

| Erreur | Cause | Solution |
| --- | --- | --- |
| **"CUDA not available"** | Utilisation du processeur (CPU). | Réinstallez PyTorch avec la commande spécifique `--index-url`. |
| **"AttributeError: module 'mediapipe'..."** | Conflit de version. | `pip uninstall mediapipe controlnet_aux` et installez `opencv-python`. |
| **Image noire / mauvaise qualité (Turbo)** | Guidance Scale trop élevé pour le mode LCM. | Le code gère cela (passage à 1.5). Ne modifiez pas les réglages manuellement. |
| **Erreur Mémoire (OOM)** | Votre GPU sature. | Fermez les applications gourmandes ou redémarrez le script Python. |

---

## 📄 Licence

Ce projet est réalisé à des fins éducatives.

* **Stable Diffusion :** CreativeML Open RAIL-M.
* **Style Simpsons :** Fan art, usage non commercial recommandé.