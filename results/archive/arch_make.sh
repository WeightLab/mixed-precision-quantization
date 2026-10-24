#!/bin/bash
# Pack the staged dev box raw data and the desktop raw files into one xz -9e archive; nothing is moved or deleted.
set -uo pipefail
A=<archive dir>; W=<repo>/work
cd $W
for f in session_k_gguf/k_Q4_K_M_k-exact.gguf session_k_gguf/k_Q4_K_M_k-exact.types.txt; do
  grep -qF "	$f" $A/desktop_index.tsv || printf '%s\t%s\t%s\n' "$(stat -c %s $f)" "$(sha256sum $f | cut -c1-64)" "$f" >> $A/desktop_index.tsv
done
cut -f3 $A/desktop_index.tsv > $A/desktop_files.txt
cp <scripts dir>/devbox_index.tsv $A/devbox_index.tsv
{ date -u; xz --version | head -1; tar --version | head -1; nproc; } > $A/archive_conditions.txt
T0=$(date +%s)
tar -cf - -C $A devbox_index.tsv desktop_index.tsv -C $A/staging devbox -C $W --transform 's,^,desktop/work/,S' -T $A/desktop_files.txt \
  | xz -9e -T4 > $A/mpq_raw_2026-10-24.tar.xz
echo "pack exit ${PIPESTATUS[*]} seconds $(( $(date +%s) - T0 ))" >> $A/archive_conditions.txt
xz -t $A/mpq_raw_2026-10-24.tar.xz && echo "xz -t ok" >> $A/archive_conditions.txt
xz -dc $A/mpq_raw_2026-10-24.tar.xz | tar -d -C $A/staging --wildcards 'devbox/*' > $A/compare_devbox.txt 2>&1; echo "compare devbox exit $?" >> $A/archive_conditions.txt
mkdir -p $A/cmp && cd $A/cmp && ln -sfn $W work && mkdir -p desktop && ln -sfn $W desktop/work
xz -dc $A/mpq_raw_2026-10-24.tar.xz | tar -d -C $A/cmp --wildcards 'desktop/*' > $A/compare_desktop.txt 2>&1; echo "compare desktop exit $?" >> $A/archive_conditions.txt
ls -l $A/mpq_raw_2026-10-24.tar.xz >> $A/archive_conditions.txt; sha256sum $A/mpq_raw_2026-10-24.tar.xz >> $A/archive_conditions.txt
date -u >> $A/archive_conditions.txt
echo ARCHIVE DONE
