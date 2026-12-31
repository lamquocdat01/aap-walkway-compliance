#!/usr/bin/env bash
# Compute-unit balance / usage rate and active sessions of THIS container's Colab account.
#   for c in aap-colab aap-colab-2 ...; do docker exec $c bash usage_all.sh; done
echo "== $(hostname)  $(date -u +%H:%M:%S) UTC"
colab usage 2>&1 | grep -v -i -E 'keyring|backend|pypi.org'
colab sessions 2>&1 | grep -v -i -E 'keyring|backend|pypi.org'
