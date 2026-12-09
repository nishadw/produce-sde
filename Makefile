PY ?= python
DATA ?= avocado

.PHONY: help install lint test smoke new-exp paper check-links synthetic synthetic-quick splits features all-models \
        ablation-sampling ablation-photos logo gradients summary foundations

help:
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-18s %s\n", $$1, $$2}'

install:            ## editable install with dev and feature extras
	$(PY) -m pip install -e ".[dev,features]"
	pre-commit install

lint:               ## ruff check + format check
	ruff check . && ruff format --check .

test:               ## CPU test suite
	$(PY) -m pytest

new-exp:            ## start a study: make new-exp SLUG=frailty-clock Q="the question"
	@test -n "$(SLUG)" || (echo "usage: make new-exp SLUG=<slug> Q=\"<question>\"" && exit 2)
	$(PY) scripts/new_experiment.py $(SLUG) --question "$(Q)"

paper:              ## paper/main.pdf: tables + figures from experiments/*/tables, then latexmk
	$(PY) scripts/reports/paper_tables.py
	cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

check-links:        ## every relative Markdown link resolves
	$(PY) scripts/check_links.py

smoke:              ## every model, one batch, synthetic (+ avocado if data/avocado exists)
	$(PY) scripts/run/smoke_all.py

synthetic:          ## fake-fruit recovery at full scale -> outputs/synthetic/
	$(PY) scripts/run/synthetic_recovery.py

synthetic-quick:    ## same, ~1 min
	$(PY) scripts/run/synthetic_recovery.py --quick

splits:             ## write the item-level split files for $(DATA)
	$(PY) scripts/data/make_splits.py data=$(DATA)
	$(PY) scripts/data/make_splits.py data=$(DATA) splits.mode=logo splits.held_out=T10
	$(PY) scripts/data/make_splits.py data=$(DATA) splits.mode=logo splits.held_out=T20
	$(PY) scripts/data/make_splits.py data=$(DATA) splits.mode=logo splits.held_out=Tamb

features:           ## cache ResNet-18 features for the avocado photos (needs [features] extra)
	$(PY) scripts/data/extract_features.py --data avocado --root data/avocado --out data/features/avocado_resnet18.npz

all-models:         ## latent ODE, latent SDE and the transformer on $(DATA)
	for m in latent_ode latent_sde transformer; do $(PY) scripts/run/train.py model=$$m data=$(DATA); done

ablation-sampling:  ## direction 3: photos every 2 / 3 days
	for k in 2 3; do for m in latent_ode latent_sde transformer; do $(PY) scripts/run/train.py model=$$m data=$(DATA) +experiment=sampling_every$$k; done; done

ablation-photos:    ## direction 4: metrics vs number of visible photos, from finished runs
	for m in latent_ode latent_sde transformer; do $(PY) scripts/run/evaluate.py outputs/runs/$${m}_$(DATA) --n-obs 1 2 3 5 8; done

logo:               ## train on two storage groups, test on the third
	for g in T10 T20 Tamb; do for m in latent_sde transformer; do $(PY) scripts/run/train.py model=$$m data=$(DATA) +experiment=logo splits.held_out=$$g; done; done

gradients:          ## backprop vs checkpointing vs adjoint for the latent SDE
	for m in backprop checkpoint adjoint; do $(PY) scripts/run/train.py model=latent_sde data=$(DATA) +experiment=gradient_methods model.method=$$m; done

summary:            ## outputs/summary.md from every finished run
	$(PY) scripts/analysis/summarize.py

foundations:        ## the original nsde experiments (gradient benchmark, local-vol calibration)
	$(PY) foundations/experiments/adjoint_tradeoffs.py --quick
	$(PY) foundations/experiments/local_vol_calibration.py
