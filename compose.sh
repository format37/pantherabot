#!/bin/bash
# Deploy: rebuild and (re)create the bot container. Run as the normal user: ./compose.sh
cd "$(dirname "$0")" || exit 1

. ./.env

sudo -E docker compose down -v
sudo -E docker compose up --build --force-recreate -d
