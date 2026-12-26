#!/usr/bin/env bash
# Fill in frames this run did not render from earlier runs listed in job.json ("reuse": [run ids, newest first]).
set -euo pipefail
mkdir -p "$2"
for id in $(python3 -c "import json; print(*json.load(open('farm/job.json')).get('reuse', []))"); do
  rm -rf .old && mkdir .old && gh run download "$id" -R "$GITHUB_REPOSITORY" -p "$1" -D .old
  find .old -type f -exec cp -n {} "$2"/ \;
done
ls "$2" | wc -l
