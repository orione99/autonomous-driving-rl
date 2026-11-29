# Autonomous Driving RL — Continuous Control & 1v1 Racing

Simulatore 2D custom sviluppato in **Python**, **Gymnasium** e **Pygame** per guida autonoma con controllo continuo, sorpassi in duelli 1v1 e valutazione zero-shot tramite algoritmi di Reinforcement Learning (**SAC**, **PPO**, **DQN**).

---

## Panoramica del Progetto

Il progetto mette a confronto diversi approcci e regimi di addestramento su un ambiente di guida personalizzato (`CarRacingEnv`), analizzando i trade-off concreti tra:
- **Velocità sul giro e aggressività nei sorpassi** (`SAC Self-Play`)
- **Regolarità, completamento e pulizia di guida** (`SAC Base` e `PPO Discreto`)
- **Stabilità su tracciati tecnici e gestione dei contatti** (`PPO Continuo` e `DQN Discreto`)

La valutazione copre sia prove in solitaria su quattro circuiti (incluso `track_unseen` per il test *zero-shot*) sia sfide dirette **1v1** con alternanza delle posizioni in griglia, esportando i risultati completi in `results/benchmark_report.json`.

---

## Struttura del Repository

```text
autonomous-driving-rl/
├── assets/
│   └── tracks/
│       ├── track_gp.png
│       ├── track_chicane.png
│       ├── track_hairpin.png
│       └── track_unseen.png
├── configs/
│   └── tracks_meta.json
├── results/
│   └── benchmark_report.json
├── src/
│   ├── __init__.py
│   └── env/
│       ├── __init__.py
│       └── car_env.py
├── demo.py
├── evaluate.py
├── generate_tracks.py
├── train.py
├── train_continuous.py
├── train_selfplay.py
├── .gitignore
├── README.md
└── requirements.txt
```

> **Nota:** le cartelle locali `.venv/`, `models/` (checkpoint e pool Self-Play) e `logs/` (log TensorBoard e valutazioni) sono escluse tramite `.gitignore` per mantenere pulito il repository Git.

---

## Ambiente (`CarRacingEnv`)

### Spazio delle osservazioni (19D)
Ogni agente riceve un vettore normalizzato a **19 dimensioni**:
- **11 raggi LiDAR vettorializzati** (`[-90°, -60°, -45°, -30°, -15°, 0°, 15°, 30°, 45°, 60°, 90°]`), capaci di rilevare sia i bordi/muri della pista sia le vetture avversarie.
- **8 feature di telemetria fisica e relativa:**
  1. Velocità longitudinale normalizzata
  2. Angolo relativo verso il checkpoint corrente
  3. Angolo relativo verso il checkpoint successivo
  4. Distanza normalizzata dall'avversario più vicino
  5. Angolo relativo verso l'avversario più vicino
  6. Stato attivo di scia / *sling-shot boost* (`0.0` o `1.0`)
  7. Differenza di avanzamento in gara rispetto all'avversario
  8. Velocità relativa rispetto all'avversario

### Spazio delle azioni e fisica
- **Controllo continuo (`Box` 2D: `[steer, pedal]`):** sterzo progressivo modulato dalla velocità, accelerazione, frenata e retromarcia reale, oppure **controllo discreto** (`Discrete(5)`) per il confronto con baseline discrete.
- **Muro morbido non bloccante:** l'uscita/contatto con i bordi applica decelazione, attrito e penalità progressiva senza bloccare del tutto la vettura, con timeout in caso di stallo prolungato o uscita continua.
- **Duelli 1v1 e *Sling-Shot Boost*:** collisioni auto-contro-auto con separazione fisica, trasferimento di impulso, decelazione e penalità dedicata; il boost si carica in scia e resta utile anche durante lo spostamento laterale per l'affiancamento e il sorpasso.

---

## Installazione e Setup

```bash
# 1. Creazione e attivazione ambiente virtuale
python -m venv .venv
.venv\Scripts\activate      # Windows (PowerShell / CMD)
# source .venv/bin/activate # Linux / macOS

# 2. Installazione dipendenze
pip install -r requirements.txt
```

---

## Come Eseguire il Progetto

### 1. Benchmark Multi-Pista (Zero-Shot) e Sfide 1v1
```bash
python evaluate.py
```
Esegue la valutazione sui 4 tracciati (`track_gp`, `track_chicane`, `track_hairpin`, `track_unseen`) e i confronti 1v1, salvando il report dettagliato in `./results/benchmark_report.json`.

### 2. Demo Interattiva
```bash
# Duello AI vs AI (default)
python demo.py --mode ai_duel --track track_unseen

# Sfida Umano vs AI
python demo.py --mode human_vs_ai --track track_unseen

# Guida in solitaria con traffico
python demo.py --mode solo --track track_gp
```

**Comandi principali in demo:**
- `[1]`–`[4]`: cambia circuito (`track_gp`, `track_chicane`, `track_hairpin`, `track_unseen`)
- `[R]`: avvia una nuova gara (reset)
- `[O]`: alterna avversario in modalità `ai_duel` (`PPO-CONT` / `SAC-BASE`)
- `[W / Su]` e `[S / Giù / Spazio]`: gas e freno/retro in modalità `human_vs_ai`
- `[A-D / Frecce]`: sterzo in modalità `human_vs_ai`
- `[H]`: mostra o nasconde la legenda a schermo
- `[ESC]`: chiude la demo

### 3. Training
```bash
# Modelli continui (SAC / PPO multi-pista)
python train_continuous.py

# Self-Play con pool avversari
python train_selfplay.py

# Baseline discrete (PPO / DQN)
python train.py
```

---

## Risultati del Benchmark (`evaluate.py`)

### Valutazione Multi-Pista (4 Tracciati — `track_unseen` in Zero-Shot)

| Modello | 3 Giri OK (Media) | Reward Medio | Giro Medio | Sorpassi Medi | Contatti Medi |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SAC Self-Play** | `80.0%` | `2328.0` | `9.96 s` | `7.10` | `7.25` |
| **SAC Base** | `85.0%` | `2275.0` | `10.18 s` | `7.70` | `5.90` |
| **PPO Discreto** | `90.0%` | `2302.0` | `10.53 s` | `7.65` | `11.05` |
| **PPO Continuo** | `60.0%*` | `1961.2` | `10.11 s` | `7.50` | `19.85` |
| **DQN Discreto** | `80.0%` | `2028.3` | `11.96 s` | `5.35` | `22.85` |

*\*Nota: `PPO Continuo` raggiunge `100.0%` su `track_gp`, `80.0%` su `track_chicane`, `60.0%` su `track_unseen` e `0.0%` su `track_hairpin`.*

### Osservazioni Chiave dai Duelli 1v1
- **SAC Self-Play vs SAC Base:** `SAC Self-Play` si impone su `track_hairpin` (`75.0%` vittorie) e mantiene un elevato volume di sorpassi (`6.75`–`13.50` a gara), mentre `SAC Base` conserva maggiore pulizia complessiva (`5.90` contatti medi in solitaria e `100.0%` di completamento su `track_chicane` e `track_unseen`).
- **SAC Self-Play vs PPO Continuo:** i duelli mostrano esiti fortemente dipendenti dal tracciato (`100.0%` vittorie SP su `track_hairpin`, `50.0%` su `track_chicane`, `0.0%` su `track_gp` e `track_unseen`) con diversi contatti ravvicinati, evidenziando come l'aggressività competitiva e la gestione dei tornanti stretti influenzino l'esito della gara.

---

## Autore

Progetto sviluppato da **Giovanni** (`orione99`) come laboratorio sperimentale di Reinforcement Learning applicato al controllo continuo e alle simulazioni di guida.