# TrafficPulse

TrafficPulse is a traffic-post analysis project built around the supplied
51,100-row labeled dataset (51,035 unique post IDs). The current pipeline
supports binary traffic relevance (`1 = traffic`, `0 = non-traffic`), a BERT
fine-tuning script, a Django REST API, PostgreSQL configuration, and a React
dashboard.

X collection is intentionally not enabled yet. The dataset does not contain
labels for incident type, sentiment, or severity, nor timestamps or map
coordinates. Those fields remain empty rather than being guessed. The map
will show posts once coordinates are supplied.

The original CNN notebook and `model.h5` are retained as legacy artifacts;
the new dashboard does not load that model. Its BERT classifier becomes
available after the training command creates the new model files.

## Architecture

1. **Training data** — import the existing headerless CSV (label, post ID,
   text, location).
2. **Text model** — fine-tune `bert-base-uncased` for traffic vs.
   non-traffic classification and evaluate on a stratified 20% test split.
3. **Enrichment-ready records** — store incident type, sentiment, severity,
   time, and coordinates as nullable fields until suitable labels or metadata
   are available.
4. **Storage and API** — Django REST Framework with PostgreSQL through
   `DATABASE_URL`; SQLite is used for local development by default.
5. **Dashboard** — React/TypeScript with an incident table, filters, summary
   cards, classifier form, and a Leaflet map for geocoded posts.

## Run locally on Windows

From the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

Set-Location .\Source_Code\Frame_work_Django\buttonpython
python manage.py migrate
python manage.py import_training_data
python manage.py runserver 127.0.0.1:8000
```

In a second terminal, from the repository root:

```powershell
Set-Location .\frontend
npm install
npm run dev
```

Open the URL printed by Vite (normally `http://127.0.0.1:5173`). Vite proxies
`/api` requests to Django on port 8000. The import command is safe to rerun; it
skips repeated IDs in the CSV and source IDs already in the database.

### Review and enrich records

To annotate records in Django admin, create an administrator account:

```powershell
python manage.py createsuperuser
```

Open `http://127.0.0.1:8000/admin/` and fill in only classifications and
metadata supported by review or source data. Mark manually reviewed traffic
labels as `Human reviewed`. The React dashboard displays unavailable fields as
`Not labeled`.

### PostgreSQL

Create a PostgreSQL database, then set `DATABASE_URL` before running Django
migrations and the server:

```powershell
$env:DATABASE_URL = "postgresql://trafficpulse:your-password@localhost:5432/trafficpulse"
```

Use the same setting in every terminal that runs Django. If it is not set,
TrafficPulse uses the ignored local database file
`Source_Code/Frame_work_Django/buttonpython/trafficpulse.sqlite3`.

## Train the BERT classifier

Install the optional ML dependencies from the repository root:

```powershell
python -m pip install -r requirements-ml.txt
```

Then run:

```powershell
python -m ml.train_classifier
```

Training downloads the public `bert-base-uncased` checkpoint, uses a
deterministic stratified 80/20 train/test split, and saves the fine-tuned model
and evaluation metrics under
`Source_Code/Frame_work_Django/buttonpython/artifacts/traffic-bert/`.
Training can be compute-intensive; a suitable PyTorch build and GPU are
recommended.

Once training finishes, restart Django. The dashboard classifier form and
`POST /api/classify/` use the saved model. Until then, that endpoint returns
HTTP 503 with a setup message.

## API

- `GET /api/health/` — API and classifier readiness.
- `GET /api/incidents/` — paginated posts; supports `search` and
  `traffic=true|false|all`.
- `GET /api/incidents/summary/` — label, timestamp, and coordinate counts.
- `GET /api/incidents/map/` — only posts with coordinates.
- `POST /api/classify/` — classify `{"text": "..."}` with the trained model
  (30 requests per minute per client).

The CSV import provides training labels and text locations. It does not
geocode locations, infer incident categories, assign severity or sentiment,
or invent post times. X ingestion and any additional supervised classifiers
should be added after the corresponding permissions, metadata, and labeled
training examples are available.
