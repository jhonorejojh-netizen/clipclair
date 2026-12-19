# ClipClair

ClipClair utilise l'intelligence artificielle pour analyser, résumer, traduire et simplifier des vidéos.

## Backend self-hosted

Le backend est une API FastAPI indépendante de Gemini, auto-hébergeable.

### Installation locale

```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Installation avec Docker

```bash
cd backend
docker build -t clipclair-backend .
docker run -p 8000:8000 clipclair-backend
```

### Variables d'environnement

| Variable | Description | Défaut |
|----------|-------------|--------|
| `WHISPER_MODEL` | Modèle faster-whisper à utiliser | `small` |
| `TEXT_MODEL` | Modèle multilingue open-weight pour résumé/simplification/traduction | `Qwen/Qwen2.5-0.5B-Instruct` |
| `ALLOWED_ORIGINS` | Origines CORS autorisées (séparées par des virgules) | `http://localhost:3000,http://localhost:8000,http://localhost:5500,http://127.0.0.1:3000,http://127.0.0.1:8000,http://127.0.0.1:5500` |

### Endpoints

- `GET /health` — vérification de l'état du service
- `POST /api/analyze` — analyse d'une vidéo (transcription, résumé, simplification, traduction)

### Avertissements

⚠️ **Les modèles open source sont téléchargés au premier démarrage.** Les modèles Whisper et Qwen sont téléchargés automatiquement depuis Hugging Face lors de la première requête. Cela peut prendre plusieurs minutes selon la connexion.

⚠️ **L'inférence CPU peut être lente.** Le backend utilise `faster-whisper` en mode CPU int8 et un modèle de génération de texte en CPU. Les performances dépendent de la machine hôte. Pour de meilleures performances, utilisez un GPU.

### Limites

- Taille maximale du fichier vidéo : 250 Mo
- Langues cibles supportées : `fr`, `en`, `es`, `pt`
- Types vidéo acceptés : mp4, webm, avi, mov, mkv, mpeg, mpg, ogv, flv, 3gp
