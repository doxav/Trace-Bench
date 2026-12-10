# Évaluer et optimiser des documents avec Trace-Bench

La même matrice compare **NoOpTrainer**, qui conserve la consigne initiale, et **PrioritySearch**, qui demande à **OptoPrime** une proposition de modification. Les deux méthodes utilisent les mêmes entrées et la même graine. La validation sert à choisir un état. Le test sert à mesurer cet état sur un autre exemple.

| Fichier dans `configs/` | Données | Génération et évaluation |
|---|---|---|
| `dea_smoke.yaml` | Trois exemples fictifs | Mode `stub`, recouvrement de mots, sans clé |
| `dea_openrouter.yaml` | Les mêmes exemples | Appels OpenRouter et score DEA local |
| `dea_multilexsum.yaml` | Trois dossiers MultiLexSum | Appels OpenRouter et score DEA local |

Les deux YAML réels limitent la génération du document à 384 jetons et la proposition de l’optimiseur à 1 024 jetons. Le modèle choisi est `openrouter/openai/gpt-4o-mini`. Une seule étape de recherche entraîne plusieurs requêtes. Le plafond par requête ne fixe aucun plafond budgétaire global. Commencer par la démonstration et limiter les dépenses du compte.

## Installation locale

Depuis la racine de Trace-Bench, créer un environnement Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'git+https://github.com/AgentOpt/Trace.git@40f4596ebc739a1a0d0d014a559f1754c5359639' \
    -e '.[dea,hf-embeddings]' 'gradio==5.50.0' 'sentence-transformers==4.1.0' \
    'transformers==4.51.3' 'huggingface-hub==0.36.2'
export TRACE_DEFAULT_LLM_BACKEND=LiteLLM LITELLM_LOCAL_MODEL_COST_MAP=True
export USE_TF=0 USE_FLAX=0 TOKENIZERS_PARALLELISM=false
```

La révision d’OpenTrace fournit `opto.trainer.objectives`. Pour le test de câblage seul, les dépendances facultatives DEA, Gradio et Hugging Face peuvent être omises en installant OpenTrace à cette révision et `pip install -e .`.

## Tests reproductibles

1. Vérifier la découverte, la séparation des jeux, la restauration des paramètres, les erreurs, la reprise, la CLI, les callbacks Gradio et le notebook. Ces tests ne demandent aucune clé. Sans `DEA_TEST_ROOT`, pytest ignore les cas qui utilisent le dépôt DEA réel.

```bash
unset DEA_RUN_OPENROUTER
python -m pytest -q -rs tests/test_dea*.py
python -m trace_bench list-tasks --bench dea
python -m trace_bench validate --strict --config configs/dea_smoke.yaml
python -m trace_bench run --config configs/dea_smoke.yaml --runs-dir runs
```

2. Tester aussi le code de [document_embedding_analysis](https://github.com/doxav/document_embedding_analysis) et ses cinq jeux de données. La résolution des sources déclenche le téléchargement si nécessaire. Le test d’optimisation impose une réponse prédéfinie et vérifie que le prompt proposé arrive bien au générateur, que le test reste réservé et que les artefacts ne contiennent pas la clé factice.

```bash
DEA_TEST_ROOT="$(python -c 'from trace_bench.dea.runtime import resolve_root; print(resolve_root())')"
export DEA_TEST_ROOT
python -m pytest -q -rs tests/test_dea*.py
```

3. Vérifier les calculs DEA sur un document de chaque corpus avec un véritable encodeur local. Le premier lancement peut télécharger MiniLM. Garder `DEA_TEST_ROOT` défini. La génération est simulée. La dernière commande exécute toute la suite de Trace-Bench.

```bash
export DEA_EMBEDDING_BACKEND=hf
export DEA_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
export DEA_TEST_ENCODER="$DEA_EMBEDDING_MODEL"
python -m pytest -q -rs tests/test_dea_integration.py -k native_encoder
python -m pytest -q -rs
```

## OpenRouter en ligne de commande

Utiliser un terminal dédié. Les variables d’environnement ci-dessous sont locales à cette session. Omettre la lecture masquée si la clé est déjà fournie dans `OPENROUTER_API_KEY`. Éviter de la copier dans le YAML ou les cellules.

```bash
unset OPENAI_API_KEY OPENAI_BASE_URL OPENAI_API_BASE
export DEA_EMBEDDING_BACKEND=hf
export DEA_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
read -r -s -p 'Clé OpenRouter ' OPENROUTER_API_KEY
echo
export OPENROUTER_API_KEY
python -m trace_bench validate --strict --config configs/dea_openrouter.yaml
python -m trace_bench run --config configs/dea_openrouter.yaml --runs-dir runs
```

Pour traiter des documents du corpus, remplacer le nom du YAML par `configs/dea_multilexsum.yaml`. Cette action transmet des extraits des dossiers à OpenRouter. Vérifier les droits et la confidentialité des documents avant l’envoi. Un juge distant peut recevoir une référence et la sortie produite. Les logs, CSV et artefacts peuvent contenir du texte et des chemins locaux.

Le test suivant déclenche **une nouvelle expérience payante** sur les exemples fictifs. Il exige les deux statuts `ok`, un score de test et les indicateurs DEA. Il se lance indépendamment de la commande précédente.

```bash
DEA_RUN_OPENROUTER=1 python -m pytest -q tests/test_dea_integration.py -k live_openrouter_matrix
```

## Interface et Google Colab

En local, démarrer Gradio dans le même environnement avec `python -m trace_bench ui --runs-dir runs --port 7860` puis ouvrir [l’interface locale](http://127.0.0.1:7860). Garder ce serveur privé, il peut déclencher des appels avec la clé du processus.

Dans **Launch Run**, choisir **openrouter**, laisser **key** vide et utiliser **picker**. Associer `dea_smoke.yaml` au mode `stub` ou l’un des deux autres fichiers au mode `real`. Régler `max_workers` sur 1 et cliquer une fois sur **Run**. Pour exécuter un YAML modifié, choisir **editor**. Dans **Browse Runs**, actualiser la liste, puis ouvrir **Job Inspector** pour examiner les paramètres retenus.

Dans [Colab](https://colab.research.google.com/), importer `10_dea_openrouter.ipynb` et sélectionner `trace-bench-dea.patch` à la demande. Le notebook prépare les révisions, l’environnement et les tests. Ajouter le secret `OPENROUTER_API_KEY`. Choisir `demo` ou `multilexsum` et activer `REAL_CLI` ou `REAL_UI`. Le choix du corpus dans le notebook règle la CLI. Dans l’interface, sélectionner le YAML correspondant séparément. La CLI demande une confirmation et Gradio attend un clic. Sauvegarder les résultats avant de fermer la session.

## Résolution des sources et données

L’adaptateur examine `eval_kwargs.repo_root`, `DEA_REPO_ROOT`, `DEA_REPO_PATH` puis un module importable contenant les scripts et `common/doc_eval.py`. Il réutilise ensuite le cache ou effectue un clonage Git partiel à la révision `c1ad9dc8c26347e173b2f240ea7f55b4e7e5f657`. Compter environ 1,1 Gio pour le cache sous `$XDG_CACHE_HOME/trace-bench/dea` ou `~/.cache/trace-bench/dea`, hors encodeur. Avec `auto_clone: false`, l’absence des sources produit une erreur. Pour changer de copie de DEA, redémarrer le processus.

La découverte et la démonstration `stub` fonctionnent sans DEA. La validation d’un corpus nommé peut déjà télécharger les sources pour lire ses CSV. Le choix d’une copie locale explicite laisse à l’utilisateur le contrôle de sa révision.

Les identifiants sont `dea:demo`, `dea:multilexsum`, `dea:bigsurvey`, `dea:arxiv`, `dea:latex`, `dea:patent` et `dea:custom`. Les corpus nommés utilisent `step2_input.csv` ou `step3.csv`. Le découpage prend les lignes successives, dans l’ordre apprentissage, validation et test. Les identifiants doivent être distincts. `batch_size` regroupe seulement les exemples d’apprentissage. `num_test: 0` désactive le test.

Pour un CSV personnalisé, fournir un `task_id` unique, un `request_prompt` et, pour le calcul DEA, un `dea_solution_path` vers la solution JSON au format DEA. Les chemins relatifs de solution et de sources partent de la racine DEA. `gold_summary` sert au contrôle lexical. Le générateur reçoit les champs publics et exclut notamment `gold_summary` et `context`. Vérifier aussi que les consignes et les sources ne contiennent pas la réponse attendue.

```yaml
tasks:
  - id: dea:custom
    eval_kwargs:
      input_csv: ./mes_documents.csv
      num_train: 4
      num_validate: 2
      num_test: 2
      batch_size: 2
      optimization_method: direct_dea
      generation_backend: openrouter
      train_model_params: true
      initial_model_params: {generation_temperature: 0.1, generation_max_tokens: 512}
      max_generation_tokens: 512
      objective_mode: weighted
      weights: {score: 1.0, execution_duration_score: 0.1}
```

Le générateur OpenRouter répartit `max_source_chars` (48 000 par défaut) entre les fichiers `.md`, `.txt` ou `.tex` listés dans `source_paths_json`, à l’intérieur du dépôt DEA. Le plafond porte sur ces extraits, hors consignes. C’est un budget de caractères. Si le modèle refuse la taille du contexte, réduire ce budget. Les documents longs peuvent être tronqués.

## Choisir ce qui est optimisé et mesuré

- `llm.model` désigne le modèle LiteLLM utilisé par l’optimiseur. `target_model_id` permet de choisir un autre générateur. Pour OpenRouter, conserver le préfixe `openrouter/` sur le modèle LiteLLM. Le client HTTP direct le retire.
- `optimize_target: model` optimise la consigne système. `train_model_params: true` ajoute les paramètres JSON. `model_prompt_mode` accepte `bridge_field`, `wrapped`, `both` et `none`. Le dernier impose de rendre les paramètres JSON entraînables.
- `optimize_target: tool` requiert `generation_backend: bridge` et un pont OpenWebUI opérationnel. Renseigner `bridge_url`, `target_model_id` et `initial_tool_params`. Activer `strict_exposed_tool_params` pour appliquer les restrictions du pont.
- `objective_mode` accepte `scalar`, `weighted` et `pareto`. En mode pondéré, spécifier les poids positifs et mettre les métriques à minimiser dans `minimize`. En mode Pareto, `pareto_metrics` fournit les axes aux trainers compatibles. Les colonnes récapitulatives restent scalaires.

| `optimization_method` | Comportement |
|---|---|
| `direct_dea` | Comparaison native avec la solution, incluant structure, contenu, ressources et ROUGE. L’encodeur est sélectionné par environnement. |
| `direct_dea_judge` | Ajoute le juge DEA. Configurer `DEA_JUDGE_MODEL` dans le format de l’API utilisée (par exemple `openai/gpt-4o-mini` pour OpenRouter). Le juge natif utilise le client compatible OpenAI du processus. Une indisponibilité du juge fait échouer le job. |
| `direct_llm_judge` | Juge distinct via `judge_model`, `judge_base_url`, `judge_api_key_env`, `judge_system_prompt` et `judge_prompt_template`. Une URL externe requiert une variable de clé dédiée. |
| `step2_promptfoo` | Évalue les candidats déjà produits par OpenRouter ou le pont. |
| `step3_promptfoo` | Délègue la génération au fournisseur HTTP du YAML Promptfoo. Configurer `generation_backend: bridge`. |

Les deux dernières méthodes nécessitent `promptfoo` dans le PATH. Version essayée localement avec Node 24 et `npm install -g promptfoo@0.127.0`. Les YAML DEA sélectionnent leurs propres assertions et peuvent activer un juge. Pour `demo`, `custom` ou une URL Step 3 différente, fournir un `promptfoo_config` de confiance. Il doit produire un résultat par `task_id` avec un seul fournisseur et un seul prompt, sans tests supplémentaires. `promptfoo_workdir` choisit le dossier de travail. Le code de sortie 100 signale des assertions échouées, une éventualité normale pour un candidat. Les erreurs techniques sont remontées séparément.

## Interpréter les résultats

Dans le dossier annoncé par `Run dir`, vérifier `status` pour chaque ligne de `results.csv`. Examiner `score_val_initial`, `score_val_final` et `score_test` ainsi que les paramètres de `jobs/<job_id>/artifacts/best_state.yaml`. Chaque évaluation produit sous `artifacts/dea/` un `metrics.json` et le texte disponible dans `candidate.md`. Contrôler `mode`, `split`, `task_ids` et, pour DEA natif, `metrics.dea_status_ok` et `metrics.dea_composite`. Un mauvais candidat peut recevoir un score nul valide.

La durée complète inclut l’évaluation et peut inclure le chargement initial de l’encodeur. Les compteurs fournis par le générateur sont des moyennes par exemple du lot. Ils ne couvrent pas nécessairement l’optimiseur, les juges et les appels masqués par le pont. Consulter le fournisseur pour la facturation. Une démonstration sur un seul exemple de test vérifie le parcours. Pour estimer un gain, augmenter les effectifs et le nombre de graines, conserver les mêmes corpus, modèles et budgets, puis comparer les résultats appariés et leur dispersion.
