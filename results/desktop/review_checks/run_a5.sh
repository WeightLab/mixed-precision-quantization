#!/bin/bash
# A5: size and sha256 of every file under work/ modified after the 2026-10-24 archive (llama.cpp build excluded)
O=~/compression/runs/rc/a5; mkdir -p $O
cd ~/compression/mixed-precision-quantization/work
echo "start $(date -u +%FT%TZ)" > $O/a5.log
find . -path ./llama.cpp -prune -o -type f -newermt "2026-10-24 21:00:00 UTC" -print | sort > $O/files.txt
wc -l < $O/files.txt >> $O/a5.log
printf "path\tbytes\tsha256\n" > $O/work_sha256_after_2026-10-24.tsv
while IFS= read -r f; do
  printf "%s\t%s\t%s\n" "${f#./}" "$(stat -c %s "$f")" "$(nice -n 19 sha256sum "$f" | cut -d' ' -f1)"
done < $O/files.txt >> $O/work_sha256_after_2026-10-24.tsv
echo "A5 DONE $(date -u +%FT%TZ)" >> $O/a5.log
