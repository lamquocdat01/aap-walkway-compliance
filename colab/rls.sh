#!/usr/bin/env bash
# List a remote folder of a running session (read-only):  docker exec <ctr> bash rls.sh <session> <remote_dir>
timeout "${T:-25}" colab ls -s "$1" "$2" 2>&1 | grep -v -i -E 'keyring|backend|pypi.org'
