.PHONY: up dev down logs ps test clean

up:      ## build and start everything
	docker compose up --build -d
	@echo "Open http://localhost:$${WEB_PORT:-8080}"

dev:     ## start with live reload
	docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build

down:    ## stop containers (keeps the downloaded model)
	docker compose down

logs:    ## follow logs from both containers
	docker compose logs -f

ps:      ## show containers and their health
	docker compose ps

test:    ## run API tests (no Docker or torch needed)
	cd api && pip install -q -r requirements-dev.txt && python -m pytest -q

clean:   ## stop and delete the model cache volume too
	docker compose down -v
