#!/usr/bin/env bash
# Retained path fails closed after the 2026-11-03 monitoring correction.
set -euo pipefail
echo 'Local LLM monitoring is disabled. Use hosted Luna with low or medium reasoning.' >&2
exit 1
