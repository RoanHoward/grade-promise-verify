#!/bin/sh
# Download the ELLIPSE files that are not kept in git.
# Run from the project folder:  sh scripts/get_data.sh
#
# Source: https://github.com/scrosseye/ELLIPSE-Corpus (licence CC BY 4.0)
# Cite: Crossley et al. (2023), International Journal of Learner Corpus Research 9(2).
set -e

D=data/ellipse/download
mkdir -p "$D" data/ellipse/test_extracted
BASE=https://raw.githubusercontent.com/scrosseye/ELLIPSE-Corpus/main

for f in ELLIPSE_Final_github_train.csv ELLIPSE_Final_github_test.zip ELL_Rubrics.docx README.md; do
  curl -sSfL -o "$D/$f" "$BASE/$f"
  echo "got $f"
done

# The test file is a zip with a password. The dataset's own README gives it.
tar -xf "$D/ELLIPSE_Final_github_test.zip" -C data/ellipse/test_extracted --passphrase ellipse_test \
  || unzip -o -P ellipse_test "$D/ELLIPSE_Final_github_test.zip" -d data/ellipse/test_extracted
echo "done"
