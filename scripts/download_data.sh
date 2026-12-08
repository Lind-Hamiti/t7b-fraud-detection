#!/usr/bin/env bash
# Downloads the public fraud data sets used by T7-B into data/raw (not committed to git).
#   PaySim (Kaggle ealaxi/paysim1, CC BY-SA 4.0)              ~186 MB zip / 494 MB CSV
#   ULB credit card fraud (Kaggle mlg-ulb/creditcardfraud, ODbL) ~69 MB zip / 151 MB CSV
set -euo pipefail
cd "$(dirname "$0")/.."
fetch() {  # name slug csv
  mkdir -p "data/raw/$1"
  if [ -f "data/raw/$1/$3" ]; then echo "$1: already present"; return; fi
  echo "$1: downloading $2 ..."
  curl -L --fail -o "data/raw/$1/$1.zip" "https://www.kaggle.com/api/v1/datasets/download/$2"
  unzip -o -q "data/raw/$1/$1.zip" -d "data/raw/$1"
  ls -la "data/raw/$1/$3"
}
fetch paysim ealaxi/paysim1 PS_20174392719_1491204439457_log.csv
fetch ulb mlg-ulb/creditcardfraud creditcard.csv
