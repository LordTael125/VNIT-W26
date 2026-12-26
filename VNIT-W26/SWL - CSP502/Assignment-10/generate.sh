#!/bin/bash
n=${1:-1000}
output=${2:-data/events.log}
awk -v n="$n" 'BEGIN {
for (i=1; i<=n; i++) {
    if (i%50==0) print "INVALID_RECORD"
    else if (i%10==0)
        print "2026-12-02 10:00:00 LOGIN_FAILED user001 10.10.1.1 -"
    else if (i%3==0)
        printf "2026-12-02 10:00:00 LOGIN_FAILED user%03d 10.10.1.%d -\n", i%20+1,i%10+1
    else if (i%2==0)
        printf "2026-12-02 10:00:00 FILE_ACCESS user%03d 10.10.1.%d file%d.txt\n", i%20+1,i%10+1,i%5+1
    else
        printf "2026-12-02 10:00:00 LOGIN user%03d 10.10.1.%d -\n", i%20+1,i%10+1
}
}' > "$output"
