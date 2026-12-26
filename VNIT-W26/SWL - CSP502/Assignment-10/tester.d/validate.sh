#!/bin/bash
if [ -z "$1" ]; then
    echo "Usage: $0 <logfile>"
    exit 1
fi

awk '
{
    total++
    if (NF == 6 && ($3 == "LOGIN" || $3 == "LOGIN_FAILED" || $3 == "FILE_ACCESS")) {
        valid++
        if ($3 == "LOGIN_FAILED") failed_login++
        if ($3 == "FILE_ACCESS") file_access++
        ips[$5]++
        if (seen[$0]++) dups++
    } else {
        malformed++
    }
}

END {
    print "Total:", total+0
    print "Valid:", valid+0
    print "Malformed:", malformed+0
    print "LOGIN_FAILED:", failed_login+0
    print "FILE_ACCESS:", file_access+0
    print "Distinct Valid IPs:", length(ips)
    print "Duplicate Valid Occurrences:", dups+0
}' "$1"
