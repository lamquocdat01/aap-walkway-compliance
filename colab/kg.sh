#!/usr/bin/env bash
# Kaggle CLI with the project token:  docker exec aap-colab bash kg.sh <kaggle args...>
export KAGGLE_API_TOKEN="$(tr -d '\r\n ' < /workspace/.kaggle_secrets/kaggle_api_token.txt)"
exec kaggle "$@"
