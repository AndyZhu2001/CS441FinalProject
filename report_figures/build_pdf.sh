#!/bin/sh
# Rebuild report.pdf from report.md (needs pandoc and Google Chrome). Run from the repo root.
set -e
T="$(mktemp -d)"
sed 's/\(\[TODO[^]]*\]\)/<mark>\1<\/mark>/g' report.md > "$T/r.md"
pandoc "$T/r.md" -f markdown-implicit_figures -s --embed-resources --resource-path=. \
  --metadata pagetitle="CS 441 Final Project Report" --css report_figures/report.css -o "$T/r.html"
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless --no-pdf-header-footer \
  --user-data-dir="$T/chrome" --print-to-pdf="$PWD/report.pdf" "file://$T/r.html"
