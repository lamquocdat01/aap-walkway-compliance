#!/usr/bin/env bash
# Is an account blocked, or only out of GPU?  A CPU runtime costs no GPU quota. Always stops the session.
#   docker exec aap-colab bash probe_cpu.sh <account N>
n="$1"; cfg=/workspace/colab-cli-config; [ "$n" = 1 ] || cfg="/workspace/colab-cli-config-$n"
export HOME="/tmp/acct$n"; mkdir -p "$HOME/.config"; ln -sfn "$cfg" "$HOME/.config/colab-cli"
S=cpuprobe
if timeout 120 colab new -s $S >/tmp/cpuprobe.$n 2>&1; then echo "account $n: CPU runtime OK (not blocked; GPU quota only)"
else echo "account $n: CPU runtime FAILED: $(grep -v -i keyring /tmp/cpuprobe.$n | tail -2 | cut -c1-200)"; fi
timeout 60 colab stop -s $S >/dev/null 2>&1
