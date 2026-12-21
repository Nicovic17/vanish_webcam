#!/bin/bash
exec "$(dirname "$0")/START_LOCAL.command" --no-virtual-camera "$@"
