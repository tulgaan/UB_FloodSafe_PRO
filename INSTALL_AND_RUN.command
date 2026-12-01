#!/bin/bash
set -e
cd "$(dirname "$0")"
OLD="$HOME/Desktop/UB_FloodSafe 2/data/raw"
mkdir -p data/raw
if [ -d "$OLD" ]; then
  echo "Өмнөх бодит GIS өгөгдлийг шалгаж байна..."
  for item in "$OLD"/*; do
    [ -f "$item" ] || continue
    if [ ! -e "data/raw/$(basename "$item")" ]; then cp "$item" data/raw/; fi
  done
fi
if [ ! -d .venv ]; then python3 -m venv .venv; fi
source .venv/bin/activate
if ! python -c 'import streamlit, geopandas, rasterio' >/dev/null 2>&1; then
  python -m pip install --upgrade pip
  python -m pip install -r requirements.txt
fi
python -m streamlit run app.py
